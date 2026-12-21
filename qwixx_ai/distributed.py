"""Centralized training coordinator with browser-generated, server-verified games."""
import socket
from urllib.parse import urlsplit
import json, os, random, secrets, threading, time, copy, uuid, smtplib, logging, hashlib, base64, re
from collections import deque
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import torch
from torch import nn
from .checkpoint_io import read_checkpoint
from .core import Game
from .env import observe,mask,encode,decode
from .model import (network,choose,save,load,export_policy,model_architecture,
                    model_input_size,DUELING_ARCH)
from .atomic import atomic_checkpoint
from .heuristic_v2 import heuristic_v2
from .rollout_policy import rollout_policy
from .tournament import evaluate
from .web import HTML as GAME_HTML, Session
from .favicon import FAVICON_SVG
from .social_preview import SOCIAL_PREVIEW_PNG
from .storage import private_database
from .player_stats import PlayerStats
from .learning import potential, shaped_reward, terminal_reward

ROOT=Path(os.getenv('QWIXX_DATA', Path.cwd()/'runs'))
ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
WORKER_TOKEN=os.getenv('QWIXX_WORKER_TOKEN','')
ADMIN_TOKEN=os.getenv('QWIXX_ADMIN_TOKEN','')
DEFAULT_PUBLIC_ORIGIN='https://qwixx.dwights.dev'


def public_origin(value):
    """Accept only an HTTP(S) origin, never request-derived host headers."""
    if not re.fullmatch(r'https?://[A-Za-z0-9.-]+(?::[0-9]+)?/?', value):
        raise ValueError('QWIXX_PUBLIC_ORIGIN must be an HTTP(S) origin')
    parsed=urlsplit(value)
    if not parsed.hostname or parsed.port == 0:
        raise ValueError('QWIXX_PUBLIC_ORIGIN must have a valid host and port')
    return value.rstrip('/')


PUBLIC_ORIGIN=public_origin(os.getenv('QWIXX_PUBLIC_ORIGIN', DEFAULT_PUBLIC_ORIGIN))


def secure_cookies():
    """Only trust server settings, including explicitly configured TLS termination."""
    return (os.getenv('QWIXX_COOKIE_SECURE','false').lower()=='true'
            or PUBLIC_ORIGIN.startswith('https://'))


MAX_BODY=350_000


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def reject_noninteger(value):
    # No POST endpoint accepts floating-point fields.
    raise ValueError("Unsupported number")


def parse_move(data):
    sid = data.get('session_id')
    if not isinstance(sid, str) or not 1 <= len(sid) <= 64 or not sid.isascii() or not sid.isalnum():
        raise ValueError("Invalid session identifier")
    action = data.get('action')
    if action is None:
        return sid, None
    if (not isinstance(action, list) or len(action) != 3
            or type(action[0]) is not int or not 0 <= action[0] <= 3
            or type(action[1]) is not int or not 2 <= action[1] <= 12
            or type(action[2]) is not bool):
        raise ValueError("Invalid move")
    return sid, tuple(action)

MAX_PENDING=500
MAX_BROWSER_WORKERS=max(1,min(8,int(os.getenv('QWIXX_MAX_BROWSER_WORKERS','2'))))


def env_enabled(name, default=True):
    return os.getenv(name, str(default)).strip().lower() in ('1', 'true', 'yes', 'on')


INFERENCE_ONLY=env_enabled('QWIXX_INFERENCE_ONLY', False)
TRAINING_ENABLED=env_enabled('QWIXX_TRAINING_ENABLED', True) and not INFERENCE_ONLY
BROWSER_TRAINING_ENABLED=env_enabled('QWIXX_BROWSER_TRAINING_ENABLED', True) and TRAINING_ENABLED


def content_security_policy(page):
    """Build a CSP from the exact inline scripts in the HTML response."""
    hashes=[]
    for script in re.findall(r'<script(?:\\s[^>]*)?>(.*?)</script>',page,flags=re.I|re.S):
        digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
    script_src=" ".join(["'self'",*hashes,"https://static.cloudflareinsights.com"])
    return (
        "default-src 'self'; "
        f"script-src {script_src}; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "media-src 'none'; "
        "font-src 'self'; "
        "worker-src 'self'; "
        "manifest-src 'self'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'; "
        "form-action 'self'; "
        "require-trusted-types-for 'script'; "
        "trusted-types qwixx-html"
    )


class Coordinator:
    def __init__(self):
        self.lock=threading.RLock();self.training_lock=threading.Lock();self.rng=random.Random()
        self.pending={};self.replay=deque(maxlen=50000);self.priorities=deque(maxlen=50000);self.replay_revision=0
        self.db=private_database(ROOT/'training.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS games (id INTEGER PRIMARY KEY, source TEXT NOT NULL, scores TEXT NOT NULL, moves TEXT, created REAL NOT NULL, seed INTEGER)')
        columns={row[1] for row in self.db.execute('PRAGMA table_info(games)')}
        if 'seed' not in columns:self.db.execute('ALTER TABLE games ADD COLUMN seed INTEGER')
        self.db.commit()
        self.recent_games=deque(maxlen=200)
        self.started_at=time.time()
        self._restore_replay()
        self.games=0;self.browser_games=0;self.central_games=0;self.updates=0
        self.best=-1.;self.version=0;self.last_loss=None;self.last_eval=None
        self.player_stats=PlayerStats(ROOT/'players.sqlite3')
        self.sessions={};self.promoted_at=None;self.best_model=None;self.league=deque(maxlen=12)
        self.obs_size=len(observe(Game()))
        self.model=network(self.obs_size);self.target=network(self.obs_size)
        checkpoint=ROOT/'latest.pt'
        if checkpoint.exists():
            try:
                loaded=load(checkpoint)
                if model_input_size(loaded)!=self.obs_size or model_architecture(loaded)!=DUELING_ARCH:
                    print('Legacy checkpoint has incompatible observations/architecture; starting a new model',flush=True)
                else:
                    self.model=loaded
            except Exception as exc:
                print('Checkpoint load failed:',exc,flush=True)
        self.target.load_state_dict(self.model.state_dict())
        best_path=ROOT/'best.pt'
        if best_path.exists():
            try:
                candidate=load(best_path)
                if model_input_size(candidate)!=self.obs_size or model_architecture(candidate)!=DUELING_ARCH:
                    raise ValueError('Legacy champion observation/architecture')
                self.best_model=candidate
                self.best=float(read_checkpoint(best_path).get('win_share',-1))
                self.league.append(copy.deepcopy(candidate).eval())
            except Exception as exc:print('Best checkpoint load failed:',exc,flush=True)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=3e-4)
        state_path=ROOT/'trainer.pt'
        if state_path.exists():
            try:
                state=read_checkpoint(state_path)
                if model_input_size(self.model)!=self.obs_size or model_architecture(self.model)!=DUELING_ARCH:
                    raise ValueError('Incompatible current model')
                if checkpoint.exists():
                    saved=load(checkpoint)
                    if model_input_size(saved)!=self.obs_size or model_architecture(saved)!=DUELING_ARCH:
                        raise ValueError('Legacy optimizer state; starting fresh')
                if any(type(state.get(k,0)) is not int or not 0 <= state.get(k,0) < 2**63
                       for k in ('updates','games','version')):
                    raise ValueError('Invalid trainer counters')
                self.optimizer.load_state_dict(state['optimizer'])
                self.updates=state.get('updates',0)
                self.games=state.get('games',0)
                self.version=state.get('version',0)
            except Exception as exc:print('Trainer state recovery failed:',exc,flush=True)
        self.stop=threading.Event();self.paused=threading.Event()
        if not TRAINING_ENABLED:self.paused.set()
        self.log=ROOT/'metrics.jsonl'
    def ticket(self, peer=None):
        with self.lock:
            now=time.time()
            for key,item in list(self.pending.items()):
                if now-item[1]>900:self.pending.pop(key,None)
            if len(self.pending)>=MAX_PENDING:raise ValueError('Too many outstanding tickets')
            if peer is not None and sum(len(item)>2 and item[2]==peer for item in self.pending.values())>=100:
                raise ValueError('Too many outstanding tickets for peer')
            token=secrets.token_urlsafe(24);seed=self.rng.randrange(2**31)
            self.pending[token]=(seed,now,peer)
            return {'ticket':token,'seed':seed,'max_moves':1000,'policy_version':self.version}
    def accept(self,data,*,peer=None):
        if not isinstance(data,dict) or data.keys() != {'ticket','moves'}:raise ValueError('Invalid submission')
        token=data.get('ticket');moves=data.get('moves')
        if not isinstance(token,str) or not isinstance(moves,list) or len(moves)>1000:raise ValueError('Invalid submission')
        with self.lock:
            item=self.pending.get(token)
            if item and len(item)>2 and item[2]!=peer:raise ValueError('Expired or unknown ticket')
            self.pending.pop(token,None)
            if item is None or time.time()-item[1]>900:raise ValueError('Expired or unknown ticket')
            seed=item[0]
        game=Game(seed=seed);last=[None]*4;transitions=[]
        try:
            for code in moves:
                if type(code)!=int or not 0<=code<89:raise ValueError('Invalid move code')
                if game.done:raise ValueError('Extra moves after game end')
                if not mask(game)[code]:raise ValueError('Illegal move')
                who=game.actor
                if last[who] is not None:
                    s,a,start,p0=last[who]
                    reward=shaped_reward((game.scores()[who]-start)/25,p0,potential(game,who),False)
                    transitions.append((s,a,reward,observe(game),False,mask(game)))
                last[who]=(observe(game).copy(),code,game.scores()[who],potential(game,who));game.step(decode(code))
            if not game.done:raise ValueError('Incomplete game')
        except Exception as exc:raise ValueError(str(exc)) from exc
        scores=game.scores()
        for who,item in enumerate(last):
            if item is not None:
                s,a,start,p0=item
                reward=shaped_reward((scores[who]-start)/25,p0,0,True)+terminal_reward(scores,who)
                transitions.append((s,a,reward,observe(game),True,mask(game)))
        with self.lock:
            self._add_transitions(transitions);self.games+=1;self.browser_games+=1
            self._record('browser',scores,moves,seed)
        return {'accepted':True,'scores':scores,'transitions':len(transitions)}
    def _sample_training_opponent(self):
        """Sample one stable opponent identity for a full self-play game."""
        roll=self.rng.random()
        if self.best_model is not None and roll<0.40:
            return ('best',self.best_model)
        if self.league and roll<0.75:
            return ('league',self.rng.choice(list(self.league)))
        if roll<0.95:
            return ('rollout',None)
        return ('heuristic',None)

    def _training_roster(self):
        """Assign one policy per seat and rotate the learner seat uniformly."""
        learner=self.rng.randrange(4)
        roster=[self._sample_training_opponent() for _ in range(4)]
        roster[learner]=('current',self.model)
        return roster

    def _training_action(self,spec,game):
        kind,policy=spec
        if kind=='current':
            return choose(policy,game,epsilon=self.exploration())
        if kind in ('best','league'):
            return choose(policy,game,epsilon=0.04)
        if kind=='rollout':
            return rollout_policy(game)
        return heuristic_v2(game)

    def central_rollout(self):
        seed=self.rng.randrange(2**31)
        g=Game(seed=seed);last=[None]*4;transitions=[];moves=[]
        with self.lock:
            roster=self._training_roster()
        while not g.done:
            who=g.actor
            if last[who] is not None:
                s,a,start,p0=last[who]
                reward=shaped_reward((g.scores()[who]-start)/25,p0,potential(g,who),False)
                transitions.append((s,a,reward,observe(g),False,mask(g)))
            if roster[who][0]=='current':
                with self.training_lock:a=self._training_action(roster[who],g)
            else:
                a=self._training_action(roster[who],g)
            last[who]=(observe(g).copy(),encode(a),g.scores()[who],potential(g,who));moves.append(encode(a));g.step(a)
        scores=g.scores()
        for who,item in enumerate(last):
            if item is not None:
                s,a,start,p0=item
                reward=shaped_reward((scores[who]-start)/25,p0,0,True)+terminal_reward(scores,who)
                transitions.append((s,a,reward,observe(g),True,mask(g)))
        with self.lock:
            self._add_transitions(transitions);self.games+=1;self.central_games+=1
            self._record('central',scores,moves,seed)
    def exploration(self):
        return max(0.04,0.30*(0.99997**self.updates))
    def _add_transitions(self,items):
        self.replay.extend(items)
        self.priorities.extend([max(self.priorities,default=1.0)]*len(items))
        self.replay_revision+=1
    def _record(self,source,scores,moves,seed=None):
        self.db.execute('INSERT INTO games(source,scores,moves,created,seed) VALUES(?,?,?,?,?)',(source,json.dumps(scores),json.dumps(moves) if moves is not None else None,time.time(),seed))
        self.db.commit()
        self.recent_games.append({'source':source,'scores':scores})
    def _restore_replay(self):
        rows=self.db.execute('SELECT seed,moves FROM games WHERE seed IS NOT NULL AND moves IS NOT NULL ORDER BY id DESC LIMIT 100').fetchall()
        for seed,encoded in reversed(rows):
            try:
                g=Game(seed=seed);last=[None]*g.n;transitions=[]
                for code in json.loads(encoded):
                    if g.done or not mask(g)[code]:raise ValueError('Incompatible game log')
                    who=g.actor
                    if last[who] is not None:
                        state,action,start,p0=last[who]
                        reward=shaped_reward((g.scores()[who]-start)/25,p0,potential(g,who),False)
                        transitions.append((state,action,reward,observe(g),False,mask(g)))
                    last[who]=(observe(g).copy(),code,g.scores()[who],potential(g,who));g.step(decode(code))
                if not g.done:continue
                scores=g.scores()
                for who,item in enumerate(last):
                    if item is not None:
                        state,action,start,p0=item
                        reward=shaped_reward((scores[who]-start)/25,p0,0,True)+terminal_reward(scores,who)
                        transitions.append((state,action,reward,observe(g),True,mask(g)))
                self._add_transitions(transitions)
            except (ValueError,TypeError,IndexError):continue
    def history(self,limit=100):
        with self.lock:
            rows=self.db.execute('SELECT source,scores,created FROM games ORDER BY id DESC LIMIT ?',(min(max(int(limit),1),500),)).fetchall()
            return [{'source':src,'scores':json.loads(scores),'time':created} for src,scores,created in rows]
    def learn(self):
        # Keep the coordinator lock only long enough to snapshot replay metadata.
        # PyTorch forward/backward work runs under a dedicated training lock so
        # live game requests never queue behind an optimizer step.
        with self.lock:
            if len(self.replay)<256:return
            population=list(self.replay)
            priority_values=list(self.priorities)
            revision=self.replay_revision
            weights=np.asarray(priority_values,dtype=np.float64)**0.6
            probabilities=weights/weights.sum()
            indices=self.rng.choices(range(len(population)),weights=probabilities,k=64)
            batch=[population[i] for i in indices]
        ss,aa,rr,ns,dd,mm=zip(*batch)
        with self.training_lock:
            q=self.model(torch.from_numpy(np.stack(ss))).gather(1,torch.tensor(aa).long()[:,None]).squeeze(1)
            with torch.no_grad():
                nextq=self.target(torch.from_numpy(np.stack(ns)))
                nextq[~torch.from_numpy(np.stack(mm))]=-1e9
                online_next=self.model(torch.from_numpy(np.stack(ns)))
                online_next[~torch.from_numpy(np.stack(mm))]=-1e9
                best_actions=online_next.argmax(1,keepdim=True)
                target=torch.tensor(rr,dtype=torch.float32)+.99*(1-torch.tensor(dd,dtype=torch.float32))*nextq.gather(1,best_actions).squeeze(1)
            errors=(q-target).detach().abs().cpu().numpy()
            importance=(len(population)*probabilities[indices])**(-0.4)
            importance=importance/importance.max()
            losses=nn.functional.smooth_l1_loss(q,target,reduction='none')
            loss=(losses*torch.tensor(importance,dtype=torch.float32)).mean()
            self.optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),5);self.optimizer.step()
            with self.lock:
                # Replay can grow while a batch trains. Only write TD priorities
                # back when the sampled indices still refer to the same replay.
                if self.replay_revision==revision:
                    for index,error in zip(indices,errors):self.priorities[index]=float(error)+0.01
                self.updates+=1
                update_number=self.updates
                self.last_loss=round(float(loss.item()),5)
            if update_number%300==0:self.target.load_state_dict(self.model.state_dict())
    def checkpoint(self,force=False):
        # Promotion evaluation is intentionally deferred while a live game has
        # been active recently. Even lock-free evaluation is CPU-heavy enough
        # to create visible latency on small NAS hosts.
        if not force:
            idle_seconds=max(0.0,float(os.getenv('QWIXX_CHECKPOINT_IDLE_SECONDS','120')))
            now=time.time()
            with self.lock:
                if any(now-updated<idle_seconds for _,updated,_ in self.sessions.values()):return False
        # Snapshot mutable training state quickly, then do disk I/O and the
        # expensive 192-game evaluations without blocking interactive gameplay.
        with self.training_lock:
            with self.lock:
                updates=self.updates;games=self.games;version=self.version
                champion_snapshot=copy.deepcopy(self.best_model).eval() if self.best_model is not None else None
            model_snapshot=copy.deepcopy(self.model).eval()
            optimizer_state=copy.deepcopy(self.optimizer.state_dict())
        with atomic_checkpoint(ROOT / 'latest.pt') as stream:
            save(model_snapshot, stream, updates=updates, games=games)
        with atomic_checkpoint(ROOT / 'trainer.pt') as stream:
            torch.save({'optimizer':optimizer_state,'updates':updates,'games':games,'version':version}, stream)
        result=evaluate(model_snapshot,192,seed=123450)
        champion_eval=evaluate(champion_snapshot,192,seed=123450) if champion_snapshot is not None else None
        result['champion_win_share']=champion_eval['win_share'] if champion_eval else None
        promoted=champion_eval is None or result['win_share']>champion_eval['win_share']+0.03
        if promoted:
            with atomic_checkpoint(ROOT / 'best.pt') as stream:
                save(model_snapshot, stream, updates=updates, games=games, win_share=result['win_share'])
        with self.lock:
            self.version+=1
            self.last_eval=result
            if promoted:
                if self.best_model is not None:self.league.append(copy.deepcopy(self.best_model).eval())
                self.best=result['win_share'];self.best_model=copy.deepcopy(model_snapshot).eval();self.promoted_at=time.time()
            metrics={'time':time.time(),**self.stats()}
        with self.log.open('a') as f:f.write(json.dumps(metrics)+'\n')
        return True
    def new_session(self,difficulty='champion',player_id=None,optimal_first_roll=False,randomize_seating=True,game_mode='standard'):
        if game_mode not in ('standard','challenge_champion'):raise ValueError('Invalid game mode')
        if game_mode=='challenge_champion':difficulty='champion'
        with self.lock:
            for key,(_,updated,_) in list(self.sessions.items()):
                if time.time()-updated>86400:self.sessions.pop(key,None)
            if len(self.sessions)>=200:raise ValueError('Too many game sessions')
            model=self.best_model
        if player_id is not None:self.player_stats.profile(player_id)
        sid=uuid.uuid4().hex;session=Session(model=model,difficulty=difficulty,game_mode=game_mode);session.reset_game(optimal_first_roll,randomize_seating)
        with self.lock:self.sessions[sid]=(session,time.time(),player_id)
        return {'session_id':sid,**session.view()}
    def session_action(self,sid,action,expected_turn=None,expected_phase=None):
        with self.lock:
            entry=self.sessions.get(sid)
            if not entry:raise ValueError('Session expired; start a new game')
            session,_,player_id=entry
        # Session locking is sufficient for a single game. Do not hold the
        # coordinator lock while AI opponents think or advance their turns.
        with session.lock:
            if expected_turn is not None and (type(expected_turn) is not int or expected_turn!=session.game.turn):raise ValueError('Game state changed; start a new game or reload')
            if expected_phase is not None and (type(expected_phase) is not int or expected_phase!=session.game.phase):raise ValueError('Step already advanced; reload game')
            session.apply_action(action,'human');session.advance();view=session.view()
            if session.game.done and player_id is not None:self.player_stats.record(sid,player_id,session.difficulty,session.game,session.ai_names,session.game_mode)
        with self.lock:
            if sid in self.sessions:self.sessions[sid]=(session,time.time(),player_id)
        return {'session_id':sid,**view}
    def session_undo_step1(self,sid,expected_turn=None,expected_phase=None):
        with self.lock:
            entry=self.sessions.get(sid)
            if not entry:raise ValueError('Session expired; start a new game')
            session,_,player_id=entry
        with session.lock:
            if expected_turn is None or type(expected_turn) is not int or expected_turn!=session.game.turn:raise ValueError('Game state changed; reload')
            if expected_phase is None or type(expected_phase) is not int or expected_phase!=session.game.phase:raise ValueError('Step already advanced; reload')
            session.undo_step1()
            view=session.view()
        with self.lock:
            if sid in self.sessions:self.sessions[sid]=(session,time.time(),player_id)
        return {'session_id':sid,**view}
    def policy_export(self):
        with self.lock:
            model=self.best_model
            version=self.version
        if model is None:
            with self.training_lock:payload=export_policy(self.model)
        else:
            payload=export_policy(model)
        return {'version':version,'observation_size':self.obs_size,**payload}
    def stats(self):
        return {'training_enabled':TRAINING_ENABLED,'browser_training_enabled':BROWSER_TRAINING_ENABLED,'inference_only':INFERENCE_ONLY,'paused':self.paused.is_set(),'uptime_seconds':int(time.time()-self.started_at),'database_games':self.db.execute('SELECT COUNT(*) FROM games').fetchone()[0],'games':self.games,'browser_games':self.browser_games,'central_games':self.central_games,'replay_size':len(self.replay),'updates':self.updates,'model_version':self.version,'loss':self.last_loss,'epsilon':self.exploration(),'best_win_share':self.best,'evaluation':self.last_eval,'promoted_at':self.promoted_at,'sessions':len(self.sessions),'league_size':len(self.league)}
    def run_rollouts(self):
        while not self.stop.is_set():
            if self.paused.is_set():self.stop.wait(.1);continue
            try:self.central_rollout()
            except Exception as exc:print('Rollout error:',repr(exc),flush=True);self.stop.wait(2)
    def run(self):
        last=time.monotonic()
        updates_per_cycle=max(1,min(10,int(os.getenv('QWIXX_TRAINING_UPDATES_PER_CYCLE','1'))))
        cycle_sleep=max(.05,min(5.0,float(os.getenv('QWIXX_TRAINING_CYCLE_SLEEP','0.20'))))
        while not self.stop.is_set():
            if self.paused.is_set():self.stop.wait(.1);continue
            try:
                for _ in range(updates_per_cycle):self.learn()
                if time.monotonic()-last>60:self.checkpoint();last=time.monotonic()
                self.stop.wait(cycle_sleep)
            except Exception as exc:print('Coordinator error:',repr(exc),flush=True);self.stop.wait(2)

WORKER_JS=r'''
let enabled=false,completed=0,busy=false,policy=null;
const inWorker=typeof document==='undefined';
const order=[Array.from({length:11},(_,i)=>i+2),Array.from({length:11},(_,i)=>i+2),Array.from({length:11},(_,i)=>12-i),Array.from({length:11},(_,i)=>12-i)];
async function refreshPolicy(){const r=await fetch('/api/policy');if(!r.ok)throw Error('Policy unavailable');policy=await r.json();}
function linear(input,layer,relu=false){return layer.b.map((bias,i)=>{let z=bias,w=layer.w[i];for(let j=0;j<input.length;j++)z+=w[j]*input[j];return relu?Math.max(0,z):z})}
function inference(input){if(policy.architecture==='dueling-v1'){let h=input;for(const layer of policy.trunk)h=linear(h,layer,true);const value=linear(h,policy.value,false)[0],adv=linear(h,policy.advantage,false),mean=adv.reduce((a,b)=>a+b,0)/adv.length;return adv.map(x=>value+x-mean)}let v=input;for(let li=0;li<policy.layers.length;li++)v=linear(v,policy.layers[li],li<policy.layers.length-1);return v;}
async function runGame(){
 if(!policy||completed%20===0)await refreshPolicy();
 const response=await fetch('/api/job');if(!response.ok)throw Error('Training unavailable. Sign in or check worker permissions.');const job=await response.json();
 let rows=Array.from({length:4},()=>Array.from({length:4},()=>[])),pen=[0,0,0,0],locks=new Set(),whiteLocks=new Set(),active=0,phase=0,marks=0,turn=0,actions=[];
 const rolls=job.rolls;let dice=rolls[0];
 function actor(){return phase===0||phase===4?active:(active+phase)%4}
 function legal(){let who=actor(),candidate=[];if(phase===4){for(let c=0;c<4;c++)for(let w=0;w<2;w++)candidate.push([c,dice[w]+dice[c+2]])}else for(let c=0;c<4;c++)candidate.push([c,dice[0]+dice[1]]);let out=[];for(const [c,n] of candidate){if(locks.has(c)&&!(phase<4&&whiteLocks.has(c)))continue;let idx=order[c].indexOf(n),row=rows[who][c];if(idx<0||row.length&&idx<=order[c].indexOf(row[row.length-1]))continue;if(idx===10){if(row.length>=5)out.push([c,n,true]);}else out.push([c,n,false]);}return out;}
 function encode(a){if(a===null)return 0;return 1+22*a[0]+2*order[a[0]].indexOf(a[1])+(a[2]?1:0)}
 function observe(){let v=[],who=actor(),seats=Array.from({length:4},(_,i)=>(who+i)%4);for(const b of seats){for(let c=0;c<4;c++)for(let n of order[c])v.push(rows[b][c].includes(n)?1:0);v.push(pen[b]/4)}for(const b of seats){for(let c=0;c<4;c++){let row=rows[b][c],last=row.length?order[c].indexOf(row[row.length-1]):-1,remaining=locks.has(c)?0:10-last;v.push(row.length/11,remaining/11,Math.min(row.length+1,12)/12,+(row.length>=5&&!locks.has(c)));}v.push(pen[b]/4);}for(let c=0;c<4;c++)v.push(locks.has(c)?1:0);for(let x of dice)v.push(x/6);v.push(((active-who+4)%4)/4,phase/5,Math.min(turn/100,1),marks/2);return v;}
 for(let t=0;t<1000;t++){if((locks.size>=2&&!(phase<4&&whiteLocks.size))||pen.some(x=>x>=4))break;const options=[null,...legal()];let a;if(Math.random()<.18)a=options[Math.floor(Math.random()*options.length)];else{const q=inference(observe());a=options.reduce((best,x)=>q[encode(x)]>q[encode(best)]?x:best,null);}actions.push(encode(a));let who=actor();if(a){rows[who][a[0]].push(a[1]);if(a[2]){locks.add(a[0]);if(phase<4)whiteLocks.add(a[0]);}if(who===active)marks++;}if(phase===4&&marks===0)pen[active]++;if((locks.size>=2&&!(phase<4&&whiteLocks.size))||pen.some(x=>x>=4))break;if(phase<4){phase++;if(phase===4)whiteLocks.clear();}else{turn++;active=(active+1)%4;phase=0;marks=0;whiteLocks.clear();dice=rolls[turn];if(!dice)throw Error('Dice stream exhausted')}}
 const r=await fetch('/api/submit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ticket:job.ticket,moves:actions})});if(!r.ok)throw Error((await r.json()).error||'Upload failed');completed++;
}
async function loop(){if(!enabled||busy)return;busy=true;try{await runGame();if(inWorker)postMessage({type:'progress',completed,version:policy.version});else document.getElementById('workerStatus').textContent=`Contributed ${completed} verified games · policy ${policy.version}`;}catch(e){if(inWorker)postMessage({type:'error',message:e.message});else document.getElementById('workerStatus').textContent='Worker error: '+e.message;}finally{busy=false;if(enabled)setTimeout(loop,1000)}}
function toggleWorker(){enabled=!enabled;if(!inWorker)document.getElementById('workerToggle').textContent=enabled?'Stop browser training':'Start browser training';if(enabled)loop()}
if(inWorker)onmessage=e=>{if(e.data==='start'&&!enabled)toggleWorker();if(e.data==='stop'&&enabled)toggleWorker()};
async function stats(){try{const x=await(await fetch('/api/stats')).json();document.getElementById('trainingStats').textContent=`Central games: ${x.central_games} | Browser games: ${x.browser_games} | Updates: ${x.updates} | Replay: ${x.replay_size} | Best win share: ${(100*x.best_win_share).toFixed(1)}% | Sessions: ${x.sessions}`;if(policy&&x.model_version!==policy.version)await refreshPolicy();}catch(e){}}
if(!inWorker){setInterval(stats,5000);stats();}
'''

def rolls_for(seed):
    g=Game(seed=seed)
    return [g.dice]+[tuple(g.rng.randint(1,6) for _ in range(6)) for _ in range(999)]

DASHBOARD_HTML=GAME_HTML.replace('</body>', '''
<hr id="training-dashboard"><h2>Distributed training</h2>
<p id="trainingStats">Loading training status…</p>
<button id="workerToggle" onclick="toggleBrowserWorkers()">Start browser training</button>
<p id="workerStatus" class="hint">Browser worker idle. Up to __MAX_BROWSER_WORKERS__ worker threads will contribute verified games without blocking the game UI.</p>
<canvas id="trainingChart" width="860" height="180" style="background:#0b1220;border-radius:8px;max-width:100%"></canvas>
<h3>Recent training games</h3><div id="trainingHistory" class="hint">Loading…</div>
<script src="/worker.js"></script><script>
let browserWorkers=[];
function toggleBrowserWorkers(){if(browserWorkers.length){for(const w of browserWorkers)w.postMessage('stop');browserWorkers=[];document.getElementById('workerToggle').textContent='Start browser training';document.getElementById('workerStatus').textContent='Browser workers stopped.';return}let count=Math.min(__MAX_BROWSER_WORKERS__,navigator.hardwareConcurrency||1);for(let i=0;i<count;i++){let w=new Worker('/worker.js');w.onmessage=e=>{if(e.data.type==='progress')document.getElementById('workerStatus').textContent=`Browser workers active · latest worker completed ${e.data.completed} · policy ${e.data.version}`;if(e.data.type==='error')document.getElementById('workerStatus').textContent='Worker error: '+e.data.message};w.postMessage('start');browserWorkers.push(w)}document.getElementById('workerToggle').textContent='Stop browser training';}
let metricPoints=[];
async function drawDashboard(){try{const x=await(await fetch('/api/stats')).json();metricPoints.push(x);metricPoints=metricPoints.slice(-60);document.getElementById('trainingStats').textContent=`Training ${x.paused?'PAUSED':'ACTIVE'} · uptime ${Math.floor(x.uptime_seconds/60)} min · Games ${x.games} · central ${x.central_games} · browser ${x.browser_games} · updates ${x.updates} · replay ${x.replay_size} · loss ${x.loss??'—'} · best ${(100*x.best_win_share).toFixed(1)}% · sessions ${x.sessions} · DB ${x.database_games}`;const c=document.getElementById('trainingChart'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#60a5fa';ctx.beginPath();metricPoints.forEach((p,i)=>{let xx=i*Math.max(1,c.width/59),yy=c.height-20-Math.min(140,(p.updates/(metricPoints[metricPoints.length-1].updates||1))*140);i?ctx.lineTo(xx,yy):ctx.moveTo(xx,yy)});ctx.stroke();const h=await(await fetch('/api/history?limit=12')).json();document.getElementById('trainingHistory').textContent=h.games.map(g=>`${g.source}: ${g.scores.join('/')}`).join(' · ')||'No persisted games yet.';}catch(e){document.getElementById('trainingStats').textContent='Training status unavailable: '+e.message}}
setInterval(drawDashboard,5000);drawDashboard();
</script></body>''').replace('__MAX_BROWSER_WORKERS__',str(MAX_BROWSER_WORKERS))
# "What's new" after an upgrade: the release build bundles changelog.json
# (scripts/build_changelog.py); without it (dev, tests) the page is unchanged
WHATS_NEW_JS=Path(__file__).with_name('whats-new.js')
CHANGELOG_JSON=Path(__file__).with_name('changelog.json')
def with_whats_new(page,changelog=CHANGELOG_JSON):
    if not changelog.is_file():return page
    tag=('<style>:root{--wn-bg:var(--panel);--wn-text:var(--text);--wn-line:var(--border);--wn-accent:var(--qw-blue)}</style>'
         '<script src="/whats-new.js" data-src="/changelog.json" data-key="qwixx.seenVersion" defer></script>')
    return page.replace('</head>',tag+'</head>',1)
DASHBOARD_HTML=with_whats_new(DASHBOARD_HTML)

class BoundedHTTPServer(ThreadingHTTPServer):
    """Limit accepted connections before allocating request threads."""

    request_deadline = 60.0

    def __init__(self, address, handler, max_connections=64):
        self.connection_slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        # A wall-clock deadline also stops clients that trickle bytes just
        # frequently enough to avoid the socket inactivity timeout.
        def expire():
            try:
                request.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        deadline = threading.Timer(self.request_deadline, expire)
        deadline.daemon = True
        try:
            deadline.start()
            super().process_request_thread(request, client_address)
        finally:
            deadline.cancel()
            self.connection_slots.release()


class Handler(BaseHTTPRequestHandler):
    # Bound idle socket reads and writes, including headers and request bodies.
    timeout = 10.0
    coord=None;session=None
    rate_lock=threading.Lock();rate_buckets={}
    guest_session_tokens={};guest_token_lock=threading.Lock()
    game_limit_per_minute=60
    inference_slots=threading.BoundedSemaphore(max(1,min(16,int(os.getenv('QWIXX_MAX_CONCURRENT_GAMES','2')))))
    rate_bucket_capacity = 2048

    def limited(self, training=False):
        # Preserve independent training and interactive quotas.
        return self._rate_limited('training' if training else 'general', 600 if training else 120)

    def game_limited(self):
        """Bound game request bursts independently of authentication and training."""
        return self._rate_limited('game', self.game_limit_per_minute)

    def _rate_limited(self, category, limit, *, principal=None):
        now = time.monotonic()
        key = (principal or self.client_address[0], category)
        with self.rate_lock:
            if key not in self.rate_buckets and len(self.rate_buckets) >= self.rate_bucket_capacity:
                for stale_key, timestamps in list(self.rate_buckets.items()):
                    if not any(now-t < 60 for t in timestamps):
                        self.rate_buckets.pop(stale_key, None)
                # Never evict active quotas to make room for new clients.
                if len(self.rate_buckets) >= self.rate_bucket_capacity:
                    return True
            bucket = [t for t in self.rate_buckets.get(key, []) if now-t < 60]
            limited = len(bucket) >= limit
            if not limited:
                bucket.append(now)
            self.rate_buckets[key] = bucket
            return limited

    def end_headers(self):
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Strict-Transport-Security','max-age=63072000; includeSubDomains; preload')
        self.send_header('Cross-Origin-Opener-Policy','same-origin-allow-popups')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','strict-origin-when-cross-origin')
        self.send_header('Permissions-Policy','camera=(), microphone=(), geolocation=(), payment=(), usb=()')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        super().end_headers()
    def reply(self,obj,status=200,ctype='application/json'):
        b=(json.dumps(obj) if ctype=='application/json' else obj).encode();self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));ctype_lower=ctype.lower();self.send_header('Content-Security-Policy',content_security_policy(obj)) if ctype_lower.startswith('text/html') else None;self.end_headers();self.wfile.write(b)
    def authorized_worker(self):
        self.worker_identity = None
        if WORKER_TOKEN:
            return secrets.compare_digest(self.headers.get('X-Worker-Token','').encode(),
                                          WORKER_TOKEN.encode())
        token = self.auth_token()
        if not token:
            return False
        player = self.coord.player_stats.authenticate(token)
        if not player:
            return False
        self.worker_identity = (player, hashlib.sha256(token.encode()).hexdigest())
        return True

    def worker_peer(self):
        identity = getattr(self, 'worker_identity', None)
        return (self.client_address[0], identity) if identity else self.client_address[0]

    def worker_quota_exceeded(self):
        identity = getattr(self, 'worker_identity', None)
        if not identity:
            return False
        return self._rate_limited('training-account', 600, principal=identity[0])

    def auth_token(self):
        from http.cookies import SimpleCookie
        cookie=SimpleCookie()
        try:cookie.load(self.headers.get('Cookie',''))
        except Exception:return ''
        return cookie['qwixx_auth'].value if 'qwixx_auth' in cookie else ''
    def player_id(self):return self.coord.player_stats.authenticate(self.auth_token())
    def guest_token(self):
        from http.cookies import SimpleCookie
        cookie=SimpleCookie()
        try:cookie.load(self.headers.get('Cookie',''))
        except Exception:return ''
        return cookie['qwixx_guest'].value if 'qwixx_guest' in cookie else ''
    def owns_session(self, sid, entry):
        if entry[2] is not None:
            return entry[2]==self.player_id()
        with self.guest_token_lock:
            expected=self.guest_session_tokens.get(sid)
        return bool(expected and secrets.compare_digest(expected.encode(),self.guest_token().encode()))
    def guest_session_reply(self, result):
        candidate=self.guest_token()
        with self.coord.lock:
            active=set(self.coord.sessions)
        with self.guest_token_lock:
            for sid in list(self.guest_session_tokens):
                if sid not in active:self.guest_session_tokens.pop(sid,None)
            # Only reuse credentials previously issued by this server.
            token=candidate if candidate and candidate in self.guest_session_tokens.values() else secrets.token_urlsafe(32)
            self.guest_session_tokens[result['session_id']]=token
        body=json.dumps(result).encode()
        self.send_response(200)
        cookie='qwixx_guest='+token+'; Path=/; HttpOnly; SameSite=Lax'
        if secure_cookies():cookie+='; Secure'
        self.send_header('Set-Cookie',cookie)
        self.send_header('Content-Type','application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers();self.wfile.write(body)
    def do_GET(self):
        try:
            if self.path=='/social-preview.png':
                body=SOCIAL_PREVIEW_PNG
                self.send_response(200);self.send_header('Content-Type','image/png');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
            if self.path=='/favicon.svg':return self.reply(FAVICON_SVG,ctype='image/svg+xml')
            if self.path=='/robots.txt':
                return self.reply('User-agent: *\nAllow: /\nDisallow: /api/\nDisallow: /training\nSitemap: https://qwixx.dwights.dev/sitemap.xml\n'.replace(DEFAULT_PUBLIC_ORIGIN,PUBLIC_ORIGIN),ctype='text/plain; charset=utf-8')
            if self.path=='/sitemap.xml':
                return self.reply('<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://qwixx.dwights.dev/</loc></url><url><loc>https://qwixx.dwights.dev/about</loc></url></urlset>'.replace(DEFAULT_PUBLIC_ORIGIN,PUBLIC_ORIGIN),ctype='application/xml; charset=utf-8')
            if self.path=='/about':
                return self.reply("""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Play Qwixx Online Against AI | Qwixx AI</title>
<link rel="canonical" href="https://qwixx.dwights.dev/about">
<meta property="og:type" content="website">
<meta property="og:title" content="Play Qwixx Online Against AI">
<meta property="og:description" content="Practice dice-game strategy and challenge the champion AI.">
<meta property="og:url" content="https://qwixx.dwights.dev/about">
<meta property="og:image" content="https://qwixx.dwights.dev/social-preview.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="Qwixx AI: colorful dice and scorecard"><meta name="twitter:image" content="https://qwixx.dwights.dev/social-preview.png"><meta name="twitter:image:alt" content="Qwixx AI: colorful dice and scorecard"><meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Play Qwixx Online Against AI">
<meta name="twitter:description" content="Practice dice-game strategy and challenge the champion AI.">
<script type="application/ld+json">{"@context":"https://schema.org","@type":"WebApplication","name":"Qwixx AI","url":"https://qwixx.dwights.dev/","applicationCategory":"GameApplication","operatingSystem":"Any","browserRequirements":"Requires JavaScript for gameplay","description":"Independent fan-made dice game with AI opponents and a champion challenge."}</script>
<meta name="description" content="Play Qwixx online against AI opponents, practice dice-game strategy and challenge the champion.">
</head><body><main>
<h1>Play Qwixx online against AI</h1>
<p>Practice the fast-paced dice game against computer opponents in your browser. Choose a difficulty, mark your scorecard and compete for the highest score.</p>
<h2>How to play</h2>
<p>Mark numbers from left to right in four colored rows. Skipped numbers cannot be marked later. More marks in a row earn more points; penalties reduce your score.</p>
<h2>Rules and scoring</h2>
<p>The red and yellow rows ascend from 2 to 12; the green and blue rows descend from 12 to 2. On each turn, all players may mark the sum of the two white dice. The active player may then mark the sum of one white die and one colored die in that color's row.</p>
<p>Only the active player takes a five-point penalty if they make no mark during their turn. To mark the final number of a row, you must already have at least five marks in that row. Locking the row adds a mark for the lock and closes that color to everyone.</p>
<p>The game ends when two colors are locked or a player receives a fourth penalty. A row with n marks scores n(n+1)/2 points: five marks score 15, six score 21, and seven score 28. Subtract five points per penalty from the total.</p>
<h2>Strategy</h2>
<ul><li>Early in the game, prefer marks that skip few numbers, preserving future opportunities.</li>
<li>Compare the benefit of an immediate mark against the numbers it permanently skips.</li>
<li>Build rows with multiple marks: each additional mark is worth more than the previous one.</li>
<li>Before locking a color, compare your score and remaining opportunities with those of your opponents. Closing a row can help a rival as well as yourself.</li>
<li>When behind late in the game, consider whether keeping the game open gives you a better chance to catch up.</li></ul>
<h2>Challenge the champion</h2>
<p>Test your strategy in a one-on-one game against the champion AI. Select Challenge the Champion when starting a new game. Compare your results over repeated games rather than judging your skill from one lucky or unlucky roll.</p>
<p><a href="/">Play Qwixx now</a></p>
<p>This is an independent fan-made game implementation.</p>
</main></body></html>""".replace(DEFAULT_PUBLIC_ORIGIN,PUBLIC_ORIGIN),ctype='text/html; charset=utf-8')
            if self.path in ('/', '/training'):
                page=DASHBOARD_HTML.replace(DEFAULT_PUBLIC_ORIGIN,PUBLIC_ORIGIN)
                if not BROWSER_TRAINING_ENABLED:
                    page=page.replace('<button id="workerToggle" onclick="toggleBrowserWorkers()">Start browser training</button>', '<p>Browser training disabled on this deployment.</p>')
                return self.reply(page,ctype='text/html; charset=utf-8')
            if self.path=='/worker.js':
                if not BROWSER_TRAINING_ENABLED:return self.reply({'error':'Browser training disabled'},403)
                return self.reply(WORKER_JS,ctype='application/javascript; charset=utf-8')
            if self.path=='/whats-new.js':return self.reply(WHATS_NEW_JS.read_text(encoding='utf-8'),ctype='application/javascript; charset=utf-8')
            if self.path=='/changelog.json':
                if not CHANGELOG_JSON.is_file():return self.reply({'error':'not found'},404)
                return self.reply(CHANGELOG_JSON.read_text(encoding='utf-8'),ctype='application/json; charset=utf-8')
            if self.path=='/health':return self.reply({'healthy':True})
            if self.path=='/api/stats':return self.reply(self.coord.stats())
            if self.path.startswith('/api/session-progress?'):
                from urllib.parse import parse_qs, urlsplit
                sid=parse_qs(urlsplit(self.path).query).get('session_id',[''])[0]
                entry=self.coord.sessions.get(sid)
                if not entry:return self.reply({'error':'Session not found'},404)
                if not self.owns_session(sid,entry):return self.reply({'error':'Forbidden'},403)
                snapshot=entry[0].thinking_view
                return self.reply({'actor':entry[0].thinking_actor,'state':snapshot})
            if self.path.startswith('/api/history'):
                try:limit=int(self.path.split('limit=',1)[1].split('&',1)[0]) if 'limit=' in self.path else 100
                except ValueError:limit=100
                return self.reply({'games':self.coord.history(limit)})
            if self.path=='/api/ai-stats' or self.path.startswith('/api/ai-stats?'):
                from urllib.parse import parse_qs, urlsplit
                query=parse_qs(urlsplit(self.path).query)
                try:return self.reply(self.coord.player_stats.ai_stats(query.get('difficulty',[None])[0]))
                except ValueError as exc:return self.reply({'error':str(exc)},400)
            if self.path=='/api/leaderboard' or self.path.startswith('/api/leaderboard?'):
                from urllib.parse import parse_qs, urlsplit
                query=parse_qs(urlsplit(self.path).query)
                try:return self.reply(self.coord.player_stats.leaderboard(query.get('difficulty',[None])[0],game_mode=query.get('game_mode',['standard'])[0]))
                except ValueError as exc:return self.reply({'error':str(exc)},400)
            if self.path=='/api/auth/me':
                pid=self.player_id();return self.reply({'player':self.coord.player_stats.profile(pid) if pid else None})
            if self.path=='/api/player-stats' or self.path.startswith('/api/player-stats?'):
                from urllib.parse import parse_qs, urlsplit
                query=parse_qs(urlsplit(self.path).query);pid=self.player_id()
                if not pid:return self.reply({'error':'Sign in required'},401)
                return self.reply(self.coord.player_stats.stats(pid,query.get('difficulty',[None])[0]))
            if self.path=='/api/policy':return self.reply(self.coord.policy_export())
            if self.path=='/api/job':
                # Ticket allocation mutates server state even though it uses GET.
                if not self.browser_post_allowed():
                    return self.reply({'error':'Cross-origin request forbidden'},403)
                if not BROWSER_TRAINING_ENABLED:return self.reply({'error':'Browser training disabled'},403)
                if self.limited(training=True):return self.reply({'error':'Rate limit exceeded'},429)
                if not self.authorized_worker():return self.reply({'error':'Unauthorized worker'},403)
                if self.worker_quota_exceeded():return self.reply({'error':'Rate limit exceeded'},429)
                try:job=self.coord.ticket(self.worker_peer())
                except ValueError:return self.reply({'error':'Training ticket capacity exhausted; retry shortly'},503)
                job['rolls']=rolls_for(job['seed']);return self.reply(job)
            self.send_error(404)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception:
            logging.exception('Unhandled HTTP GET error')
            self.reply({'error':'Internal server error'},500)
    def read_json_body(self, max_bytes=4096):
        """Read a bounded JSON object without trusting unbounded Content-Length."""
        if self.headers.get('Transfer-Encoding') is not None:
            raise ValueError('Transfer-Encoding unsupported')
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) > 1:
            raise ValueError('Duplicate Content-Length')
        raw_length = self.headers.get('Content-Length')
        if raw_length is None:
            raise ValueError('Content-Length required')
        try:
            if not raw_length.isascii() or not raw_length.isdecimal():
                raise ValueError('Invalid Content-Length')
            size = int(raw_length)
        except (ValueError, TypeError):
            raise ValueError('Invalid Content-Length') from None
        if size < 1 or size > max_bytes:
            raise ValueError('Invalid body size')
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError('Incomplete body')
            value = json.loads(body.decode("utf-8"), object_pairs_hook=unique_object,
                               parse_float=reject_noninteger, parse_constant=reject_noninteger)
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise ValueError('Invalid JSON') from None
        if not isinstance(value, dict):
            raise ValueError('JSON object required')
        return value

    def browser_post_allowed(self):
        for name in ('Origin', 'Referer', 'Host', 'Sec-Fetch-Site', 'Content-Type'):
            if hasattr(self.headers, 'get_all') and len(self.headers.get_all(name, [])) > 1:
                return False
        site = self.headers.get('Sec-Fetch-Site')
        if site in ('cross-site', 'same-site'):
            return False
        origin = self.headers.get('Origin')
        referer = self.headers.get('Referer')
        if referer is not None:
            try:
                parsed = urlsplit(referer)
            except ValueError:
                return False
            source = parsed.scheme + '://' + parsed.netloc
            if origin is not None and source != origin:
                return False
            origin = source
        if origin is None:
            # JSON requires CORS preflight, which this server does not grant.
            media = self.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
            return not self.headers.get('Cookie') or site == 'same-origin' or media == 'application/json'
        host = self.headers.get('Host')
        return origin == PUBLIC_ORIGIN or bool(host and site == 'same-origin'
                                               and origin == 'http://' + host)

    def do_POST(self):
        if not self.browser_post_allowed():
            return self.reply({'error':'Cross-origin request forbidden'},403)
        if self.path=='/api/admin':
            if not ADMIN_TOKEN or not secrets.compare_digest(self.headers.get('X-Admin-Token','').encode(),ADMIN_TOKEN.encode()):return self.reply({'error':'Unauthorized'},403)
            try:
                command=self.read_json_body(max_bytes=1000).get('command')
                if command=='pause':self.coord.paused.set()
                elif command=='resume':
                    if not TRAINING_ENABLED:raise ValueError('Training disabled by server configuration')
                    self.coord.paused.clear()
                elif command=='checkpoint':self.coord.checkpoint(force=True)
                elif command=='rollback':
                    with self.coord.lock:
                        if self.coord.best_model is None:raise ValueError('No champion checkpoint')
                        self.coord.model.load_state_dict(self.coord.best_model.state_dict());self.coord.target.load_state_dict(self.coord.best_model.state_dict());self.coord.optimizer=torch.optim.Adam(self.coord.model.parameters(),lr=3e-4);self.coord.checkpoint()
                else:raise ValueError('Unknown command')
                return self.reply({'ok':True,'paused':self.coord.paused.is_set()})
            except (ValueError,TypeError) as exc:return self.reply({'error':str(exc)},400)
        if self.path in ('/api/auth/request','/api/auth/verify','/api/auth/logout'):
            try:
                if self.limited():return self.reply({'error':'Too many requests'},429)
                data=self.read_json_body(max_bytes=1024) if self.path!='/api/auth/logout' else {}
                if self.path=='/api/auth/request':return self.reply(self.coord.player_stats.request_code(data.get('email'),data.get('name')))
                if self.path=='/api/auth/logout':
                    self.coord.player_stats.logout(self.auth_token());self.send_response(200);self.send_header('Set-Cookie','qwixx_auth=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0'+('; Secure' if secure_cookies() else ''));self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'{}');return
                result=self.coord.player_stats.verify_code(data.get('email'),data.get('code'),previous_token=self.auth_token());cookie='qwixx_auth='+result['token']+'; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000'
                if secure_cookies():cookie+='; Secure'
                body=json.dumps({'player':result['player']}).encode();self.send_response(200);self.send_header('Set-Cookie',cookie);self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
            except (ValueError,TypeError,RuntimeError) as e:return self.reply({'error':str(e)},400 if isinstance(e,ValueError) else 503)
            except (smtplib.SMTPException,OSError):
                logging.error('Email verification SMTP delivery failed')
                return self.reply({'error':'Email delivery failed. Check Gmail app password and SMTP connectivity.'},503)
        if self.path in ('/reset','/move','/undo-step1'):
            if self.game_limited():return self.reply({'error':'Too many game requests'},429)
            try:
                data=self.read_json_body(max_bytes=4096)
            except ValueError as e:return self.reply({'error':str(e)},400)
            if not self.inference_slots.acquire(blocking=False):
                return self.reply({'error':'Game server busy; retry shortly'},503)
            try:
                if self.path=='/reset':
                    guest=data.get('guest',False);optimal=data.get('optimal_first_roll',False);randomize=data.get('randomize_seating',True);game_mode=data.get('game_mode','standard')
                    if type(guest) is not bool:raise ValueError('guest must be boolean')
                    if type(optimal) is not bool:raise ValueError('optimal_first_roll must be boolean')
                    if type(randomize) is not bool:raise ValueError('randomize_seating must be boolean')
                    if game_mode not in ('standard','challenge_champion'):raise ValueError('Invalid game mode')
                    owner=None if guest else self.player_id()
                    result=self.coord.new_session(data.get('difficulty','champion'),owner,optimal,randomize,game_mode)
                    if owner is None:return self.guest_session_reply(result)
                else:
                    sid,a=parse_move(data);entry=self.coord.sessions.get(sid)
                    if entry and not self.owns_session(sid,entry):return self.reply({'error':'Session belongs to another player'},403)
                    if self.path=='/undo-step1':result=self.coord.session_undo_step1(sid,data.get('expected_turn'),data.get('expected_phase'))
                    else:result=self.coord.session_action(sid,a,data.get('expected_turn'),data.get('expected_phase'))
                return self.reply(result)
            except (ValueError,RuntimeError,KeyError,TypeError) as e:return self.reply({'error':str(e)},400)
            finally:self.inference_slots.release()
        if self.path!='/api/submit':self.send_error(404);return
        if not BROWSER_TRAINING_ENABLED:return self.reply({'error':'Browser training disabled'},403)
        if self.limited(training=True):return self.reply({'error':'Rate limit exceeded'},429)
        if not self.authorized_worker():return self.reply({'error':'Unauthorized worker'},403)
        if self.worker_quota_exceeded():return self.reply({'error':'Rate limit exceeded'},429)
        try:
            data=self.read_json_body(max_bytes=MAX_BODY);result=self.coord.accept(data,peer=self.worker_peer());self.reply(result)
        except (ValueError,json.JSONDecodeError) as e:self.reply({'error':str(e)},400)
    def log_message(self,fmt,*args):
        if os.getenv('QWIXX_HTTP_LOG'):super().log_message(fmt,*args)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    torch.set_num_threads(max(1,int(os.getenv('QWIXX_TORCH_THREADS','2'))))
    c=Coordinator();Handler.coord=c
    trainer=threading.Thread(target=c.run,daemon=True,name='central-trainer') if TRAINING_ENABLED else None
    if trainer:trainer.start()
    worker_count=max(0,min(4,int(os.getenv('QWIXX_CENTRAL_WORKERS','2')))) if TRAINING_ENABLED else 0
    workers=[threading.Thread(target=c.run_rollouts,daemon=True,name=f'rollout-{i}') for i in range(worker_count)]
    for worker in workers:worker.start()
    server=BoundedHTTPServer((a.host,a.port),Handler,max_connections=max(8,min(256,int(os.getenv('QWIXX_MAX_HTTP_CONNECTIONS','64')))))
    print(f'Qwixx distributed server: http://{a.host}:{a.port} | persistent data: {ROOT}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        c.stop.set();server.server_close()
        for worker in workers:worker.join(timeout=10)
        if trainer:trainer.join(timeout=10)
        c.checkpoint(force=True);c.db.close()
if __name__=='__main__':main()