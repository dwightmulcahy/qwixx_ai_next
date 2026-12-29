"""Launch the real Qwixx server and verify browser rendering with Chromium."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def wait_for_condition(page, expression, *, arg=None, timeout=30000):
    """Poll through Playwright evaluation without CSP-blocked wait_for_function eval."""
    deadline = time.monotonic() + timeout / 1000
    while True:
        if page.evaluate(expression, arg):
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Browser condition timed out: {expression}")
        page.wait_for_timeout(100)


def audit_accessibility(page, label):
    """Fail CI on WCAG A/AA violations without changing application CSP."""
    source = Path(__file__).resolve().parents[1] / "node_modules" / "axe-core" / "axe.min.js"
    page.evaluate(source.read_text(encoding="utf-8"))
    result = page.evaluate("""async () => await axe.run(document, {
        runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']}
    })""")
    violations = [
        (item["id"], [node["target"] for node in item["nodes"]])
        for item in result["violations"]
    ]
    assert not violations, f"{label}: {violations}"


def dismiss_first_roller(page):
    dialog = page.locator("#first-roller-modal")
    dialog.wait_for(state="visible", timeout=5000)
    assert dialog.get_by_text("First roller", exact=False).is_visible()
    dialog.get_by_role("button", name="Start game").click()
    dialog.wait_for(state="detached", timeout=5000)


def verify_public_page(browser):
    context = browser.new_context(java_script_enabled=False)
    try:
        page = context.new_page()
        response = page.goto("http://127.0.0.1:18765/about")
        assert response.status == 200
        assert page.title()
        assert page.locator("html").get_attribute("lang") == "en"
        assert page.get_by_role("main").count() == 1
        assert page.get_by_role("heading", level=1).count() == 1
        assert page.locator('meta[name="description"]').get_attribute("content")
        assert page.locator('link[rel="canonical"]').get_attribute("href").endswith("/about")
        link = page.get_by_role("link", name="Play Qwixx now")
        assert link.is_visible()
        page.keyboard.press("Tab")
        assert link.evaluate("(element) => element === document.activeElement")
        page.keyboard.press("Enter")
        page.wait_for_url("http://127.0.0.1:18765/")
    finally:
        context.close()


# The packaged release includes this document; CI normally has no changelog.
# Exercise the actual server route with strings that must never become markup.
XSS_TEXT = '<img id="wn-xss" src=x onerror="window.wnXss=1"><script>window.wnXss=1</script>'
NOTES = {
    "current": "2.1.0",
    "repository": "dwightmulcahy/qwixx_ai_next",
    "releases": [
        {"version": "2.1.0" + XSS_TEXT, "date": XSS_TEXT, "internal": 1, "sections": [
            {"type": "breaking", "title": XSS_TEXT, "items": [
                {"text": "Fixed dialog (#151) & " + XSS_TEXT + " (#152)"},
            ]},
        ]},
        {"version": "2.0.0", "internal": 2, "sections": []},
        {"version": "1.0.0", "internal": XSS_TEXT, "sections": [
            {"type": "fix", "title": "Bug fixes", "items": [{"text": "Old fix"}]},
        ]},
    ],
}


def assert_safe_notes(page, dialog):
    assert dialog.locator("img, script, iframe, [onerror], [onclick]").count() == 0
    assert page.evaluate("window.wnXss === undefined")
    assert XSS_TEXT in dialog.locator("h3").first.text_content()
    assert XSS_TEXT in dialog.locator("h4").first.text_content()
    assert XSS_TEXT in dialog.locator("li").first.text_content()
    assert dialog.locator(".wn-break").count() == 1
    assert "+ 1 internal change (build, tests, docs)" in dialog.inner_text()


def verify_whats_new(page, browser):
    # Click the real trigger, with the production Content-Security-Policy.
    trigger = page.get_by_role("button", name="What's new")
    trigger.wait_for(state="visible")
    page.evaluate("window.wnViolations = []")
    trigger.click()
    dialog = page.get_by_role("dialog", name="What's new", exact=True)
    dialog.wait_for(state="visible")
    assert_safe_notes(page, dialog)
    assert dialog.get_by_text("Old fix", exact=True).is_visible()
    assert "+ " + XSS_TEXT + " internal changes" in dialog.inner_text()
    links = dialog.locator("a").evaluate_all(
        "links => links.map(a => [a.getAttribute('href'), a.target, a.rel])"
    )
    repo = "https://github.com/dwightmulcahy/qwixx_ai_next"
    assert links == [
        [repo + "/pull/151", "_blank", "noopener noreferrer"],
        [repo + "/pull/152", "_blank", "noopener noreferrer"],
        [repo + "/releases", "_blank", "noopener noreferrer"],
    ]
    dialog.get_by_role("button", name="Got it").click()
    dialog.wait_for(state="hidden")
    trigger.focus()
    page.keyboard.press("Enter")
    dialog.wait_for(state="visible")
    dialog.get_by_role("button", name="Close", exact=True).click()
    dialog.wait_for(state="hidden")
    assert not page.evaluate("window.wnViolations")

    # An upgrade opens automatically, excludes older releases, and summarizes
    # internal-only releases. An invalid repository cannot create any link.
    upgraded = browser.new_page()
    try:
        errors = []
        upgraded.on("pageerror", lambda error: errors.append(str(error)))
        upgraded.add_init_script("""
            localStorage.setItem('qwixx.seenVersion', '1.0.0');
            window.wnViolations = [];
            document.addEventListener('securitypolicyviolation', e => {
                if (e.violatedDirective === 'require-trusted-types-for') window.wnViolations.push(e.violatedDirective);
            });
        """)
        upgraded.route("**/changelog.json", lambda route: route.fulfill(
            json={**NOTES, "repository": 'owner/repo"><img src=x onerror="window.wnXss=1">'}
        ))
        response = upgraded.goto("http://127.0.0.1:18765/", wait_until="domcontentloaded")
        csp = response.headers["content-security-policy"]
        assert "require-trusted-types-for 'script'" in csp
        assert "trusted-types qwixx-html" in csp
        automatic = upgraded.get_by_role("dialog", name="What's new since v1.0.0", exact=True)
        automatic.wait_for(state="visible")
        assert_safe_notes(upgraded, automatic)
        assert "Also v2.0.0: internal changes only" in automatic.inner_text()
        assert "Old fix" not in automatic.inner_text()
        assert automatic.locator("a").count() == 0
        assert "(#151)" in automatic.inner_text()
        assert upgraded.evaluate("localStorage.getItem('qwixx.seenVersion')") == NOTES["current"]
        automatic.get_by_role("button", name="Got it").click()
        automatic.wait_for(state="hidden")
        assert not errors, errors
        assert not upgraded.evaluate("window.wnViolations")
        # Negative control: raw HTML is still rejected by Chromium, not merely
        # absent from the console because enforcement was turned off.
        assert upgraded.evaluate("""() => {
            try { document.createElement('div').innerHTML = '<b>blocked</b>'; }
            catch (error) { return error instanceof TypeError; }
            return false;
        }""")
    finally:
        upgraded.close()


def main():
    with tempfile.TemporaryDirectory(prefix="qwixx-smoke-") as directory:
        # Stage a copy so the release-only changelog is available without
        # touching or generating any release artifact in the checkout.
        package = Path(directory) / "qwixx_ai"
        shutil.copytree(Path(__file__).resolve().parents[1] / "qwixx_ai", package)
        (package / "changelog.json").write_text(json.dumps(NOTES), encoding="utf-8")
        env = dict(os.environ, QWIXX_DATA=str(Path(directory) / "runs"), QWIXX_CENTRAL_WORKERS="0", QWIXX_PUBLIC_ORIGIN="http://127.0.0.1:18765")
        process = subprocess.Popen(
            [sys.executable, "-m", "qwixx_ai.distributed", "--host", "127.0.0.1", "--port", "18765"],
            env=env, cwd=directory,
        )
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError("Qwixx server exited before becoming healthy")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18765/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (OSError, TimeoutError):
                    time.sleep(2)
            else:
                raise RuntimeError("Qwixx server did not become healthy")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                try:
                    verify_public_page(browser)
                    public = browser.new_page()
                    try:
                        public.goto("http://127.0.0.1:18765/about")
                        audit_accessibility(public, "About")
                    finally:
                        public.close()
                    page = browser.new_page()
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.add_init_script("""
                        window.wnViolations = [];
                        document.addEventListener('securitypolicyviolation', e => {
                            if (e.violatedDirective === 'require-trusted-types-for') window.wnViolations.push(e.violatedDirective);
                        });
                    """)
                    page.goto("http://127.0.0.1:18765/", wait_until="domcontentloaded")
                    welcome = page.locator("#welcome-modal")
                    welcome.wait_for(state="visible", timeout=30000)
                    audit_accessibility(page, "Welcome dialog")
                    page.get_by_role("button", name="Register / Sign in").click()
                    email = page.locator("#auth-email")
                    email.wait_for(state="visible")
                    wait_for_condition(page, "document.activeElement === document.getElementById('auth-email')")
                    audit_accessibility(page, "Registration")
                    page.reload(wait_until="domcontentloaded")
                    welcome.wait_for(state="visible", timeout=30000)
                    assert page.get_by_role("button", name="Guest Play").is_visible()
                    assert page.get_by_role("button", name="Register / Sign in").is_visible()
                    page.get_by_role("button", name="Guest Play").click()
                    page.locator("#boards").wait_for(timeout=30000)
                    wait_for_condition(page, "document.querySelector('#boards').innerHTML.length > 100", timeout=30000)
                    assert page.evaluate("sessionStorage.getItem('qwixx-play-mode')") == "guest"
                    dismiss_first_roller(page)
                    verify_whats_new(page, browser)
                    audit_accessibility(page, "Active gameplay")
                    theme = page.locator("#theme-select")
                    theme.select_option("light")
                    assert page.locator("html").get_attribute("data-theme") == "light"
                    # Reproduce the post-merge CI regression deterministically.
                    # The randomly generated scorecard might not otherwise contain
                    # a marked green number on an inactive AI card.
                    page.evaluate("""() => {
                        window.__greenContrastFixture = {
                            roller: state.roller,
                            marks: [...state.boards[1].rows[2]]
                        };
                        state.roller = 0;
                        state.boards[1].rows[2] = [10];
                        render();
                    }""")
                    assert page.locator(
                        '.mini-card.ai-inactive .mini-row.green .mini-number.marked'
                    ).count() >= 1
                    audit_accessibility(page, "Light gameplay: inactive AI green mark")
                    page.evaluate("""() => {
                        state.roller = window.__greenContrastFixture.roller;
                        state.boards[1].rows[2] = window.__greenContrastFixture.marks;
                        delete window.__greenContrastFixture;
                        render();
                    }""")
                    audit_accessibility(page, "Light gameplay")
                    theme.select_option("dark")
                    assert page.locator("html").get_attribute("data-theme") == "dark"
                    page.set_viewport_size({"width": 390, "height": 844})
                    audit_accessibility(page, "Mobile gameplay")
                    page.set_viewport_size({"width": 1280, "height": 720})
                    version = page.locator("#app-version")
                    version.focus()
                    page.keyboard.press("Enter")
                    build = page.locator("#build-info-modal")
                    assert build.is_visible()
                    page.keyboard.press("Escape")
                    assert build.is_hidden()
                    assert version.evaluate("(el) => el === document.activeElement")
                    dice_tile = page.locator(".dice-status")
                    assert dice_tile.locator(".dice-move-controls").is_visible()
                    assert "Enter: Mark" in dice_tile.inner_text()
                    initial_tile_height = dice_tile.bounding_box()["height"]
                    initial_scorecard_y = page.locator(".human-column .scorecard").bounding_box()["y"]
                    assert initial_tile_height == 152
                    page.evaluate(
                        """() => {
                            state.roller = 3;
                            state.phase = state.boards.length;
                            moving = true;
                            thinkingActor = 3;
                            recentChanges = [
                                {type:'mark', label:'AI-Count von Qwixx marked Green 10 with a long status message'},
                                {type:'strike', label:'AI-Dicey McDiceface received a strike'},
                                {type:'lock', label:'Yellow row locked by another player'}
                            ];
                            render();
                        }"""
                    )
                    assert dice_tile.bounding_box()["height"] == initial_tile_height
                    assert page.locator(".human-column .scorecard").bounding_box()["y"] == initial_scorecard_y
                    page.evaluate("moving=false;thinkingActor=null;recentChanges=[];render()")
                    assert dice_tile.bounding_box()["height"] == initial_tile_height
                    assert page.locator(".human-column .scorecard").bounding_box()["y"] == initial_scorecard_y
                    toolbar_order = page.evaluate(
                        "Array.from(document.querySelector('.game-toolbar').children).map("
                        "el => (el.textContent || '').trim())"
                    )
                    assert toolbar_order.index("New game") < toolbar_order.index("⚙ Gameplay") < toolbar_order.index("AppearanceDarkLightAuto (system)")
                    assert page.locator(".human-column .scorecard").is_visible()
                    assert page.locator(".human-column .move-analysis-panel").is_visible()
                    assert page.evaluate(
                        "document.querySelector('.human-column .scorecard').compareDocumentPosition("
                        "document.querySelector('.human-column .move-analysis-panel')) & Node.DOCUMENT_POSITION_FOLLOWING"
                    )
                    gameplay = page.get_by_role("button", name="⚙ Gameplay")
                    assert gameplay.is_visible()
                    gameplay.click()
                    preferences = page.locator("#gameplay-modal")
                    preferences.wait_for(state="visible", timeout=5000)
                    audit_accessibility(page, "Gameplay preferences")
                    assert preferences.get_by_text("Quick Mark", exact=True).is_visible()
                    assert preferences.get_by_text("AI pace", exact=True).is_visible()
                    assert preferences.get_by_text("Motion", exact=True).is_visible()
                    assert preferences.get_by_text("Move hints", exact=True).is_visible()
                    assert preferences.get_by_text("Auto Pass", exact=True).is_visible()
                    assert preferences.get_by_text("Find optimal first roll on New Game", exact=True).is_visible()
                    auto_pass = preferences.locator("#pref-auto-pass")
                    assert auto_pass.is_checked()
                    auto_pass.uncheck()
                    assert page.evaluate("localStorage.getItem('qwixx-auto-pass')") == "off"
                    auto_pass.check()
                    assert page.evaluate("localStorage.getItem('qwixx-auto-pass')") == "on"
                    optimal_pref = preferences.locator("#pref-optimal-new-game")
                    assert not optimal_pref.is_checked()
                    preferences.get_by_role("button", name="Close gameplay preferences").click()
                    assert preferences.is_hidden()

                    # A rejected move must not suggest resetting the current game.
                    session_before_overload = page.evaluate("state.session_id")
                    page.route("**/move", lambda route: route.fulfill(
                        status=503, json={"error": "Game server busy; retry shortly"}
                    ))
                    assert page.evaluate("async () => await api('/move', {})") is None
                    assert "retry your action" in page.locator("#game-error").inner_text()
                    assert "reload" not in page.locator("#game-error").inner_text()
                    assert page.evaluate("state.session_id") == session_before_overload
                    page.unroute("**/move")
                    page.locator("#game-error").evaluate("el => el.hidden = true")

                    # New Game offers a normal roll or a server-selected optimal opening roll.
                    old_session = page.evaluate("state.session_id")
                    page.evaluate(
                        """() => {
                            const originalApi = api;
                            api = async (...args) => {
                                if (args[0] === '/reset' && args[1]?.optimal_first_roll) {
                                    await new Promise(resolve => setTimeout(resolve, 350));
                                }
                                return originalApi(...args);
                            };
                        }"""
                    )
                    page.get_by_role("button", name="New game").click()
                    new_game = page.locator("#new-game-modal")
                    new_game.wait_for(state="visible", timeout=5000)
                    audit_accessibility(page, "New game dialog")
                    assert new_game.get_by_role("button", name="Random first roll").is_visible()
                    assert new_game.get_by_role("button", name="Find optimal first roll").is_visible()
                    new_game.get_by_role("button", name="Find optimal first roll").click()
                    finding_roll = page.locator("#finding-roll-modal")
                    finding_roll.wait_for(state="visible", timeout=5000)
                    assert finding_roll.get_by_text("Finding optimal first roll…", exact=True).is_visible()
                    assert "leftmost three numbers" in finding_roll.inner_text()
                    wait_for_condition(page, 
                        "(old) => state && state.session_id && state.session_id !== old",
                        arg=old_session,
                        timeout=10000,
                    )
                    assert new_game.is_hidden()
                    assert finding_roll.is_hidden()
                    dismiss_first_roller(page)
                    assert page.evaluate(
                        """() => state.legal.some(a => {
                            const order = a[0] < 2
                                ? [2,3,4,5,6,7,8,9,10,11,12]
                                : [12,11,10,9,8,7,6,5,4,3,2];
                            return order.indexOf(a[1]) < 3;
                        })"""
                    )

                    # Gameplay preference can make New Game always search for the optimal opening.
                    gameplay.click()
                    preferences.wait_for(state="visible", timeout=5000)
                    optimal_pref = preferences.locator("#pref-optimal-new-game")
                    optimal_pref.check()
                    assert page.evaluate("localStorage.getItem('qwixx-optimal-new-game')") == "on"
                    preferences.get_by_role("button", name="Close gameplay preferences").click()
                    assert preferences.is_hidden()
                    preferred_old_session = page.evaluate("state.session_id")
                    page.get_by_role("button", name="New game").click()
                    assert new_game.is_hidden()
                    finding_roll.wait_for(state="visible", timeout=5000)
                    assert finding_roll.get_by_text("Finding optimal first roll…", exact=True).is_visible()
                    wait_for_condition(page, 
                        "(old) => state && state.session_id && state.session_id !== old",
                        arg=preferred_old_session,
                        timeout=10000,
                    )
                    assert finding_roll.is_hidden()
                    dismiss_first_roller(page)

                    # Exercise the real move controller through rejection and manual retry.
                    page.evaluate("""() => {
                        state.actor = 0;
                        state.done = false;
                        state.legal = [[0,2,false]];
                        state.boards[0].rows[0] = [];
                        pending = [0,2,false];
                        render();
                    }""")
                    snapshot = page.evaluate("structuredClone(state)")
                    attempts = []
                    def overload_then_accept(route):
                        attempts.append(route.request.post_data_json)
                        if len(attempts) == 1:
                            route.fulfill(status=503, json={"error": "Game server busy"})
                        else:
                            route.fulfill(status=200, json=snapshot)

                    page.route("**/api/session-progress?*", lambda route: route.fulfill(
                        status=200, json={"actor": None, "state": None}
                    ))
                    page.route("**/move", overload_then_accept)
                    page.evaluate("confirmPhase()")
                    wait_for_condition(page, "() => !moving && !optimisticAction && !thinkingVisible")
                    assert len(attempts) == 1
                    assert page.evaluate("state.session_id") == snapshot["session_id"]
                    assert page.evaluate("pending") == [0, 2, False]
                    assert page.locator(".number-cell.optimistic-mark").count() == 0
                    assert "retry your action" in page.locator("#game-error").inner_text()
                    page.evaluate("confirmPhase()")
                    wait_for_condition(page, "() => !moving && pending === null")
                    assert len(attempts) == 2
                    assert attempts[0] == attempts[1]
                    page.unroute("**/move")
                    page.unroute("**/api/session-progress?*")
                    page.locator("#game-error").evaluate("el => el.hidden = true")

                    # The human mark paints before the AI thinking indicator appears.
                    page.evaluate(
                        """() => {
                            state.actor = 0;
                            state.roller = 0;
                            state.phase = 0;
                            state.done = false;
                            state.legal = [[0,2,false]];
                            state.boards[0].rows[0] = [];
                            pending = [0,2,false];
                            moving = false;
                            thinkingActor = null;
                            thinkingVisible = false;
                            optimisticAction = null;
                            window.__smokeRafQueue = [];
                            window.requestAnimationFrame = cb => {
                                window.__smokeRafQueue.push(cb);
                                return window.__smokeRafQueue.length;
                            };
                            api = async () => new Promise(() => {});
                            render();
                            confirmPhase();
                        }"""
                    )
                    assert page.locator(".number-cell.optimistic-mark").is_visible()
                    assert page.locator(".ai-thinking").count() == 0
                    page.evaluate(
                        "() => { const queued=[...window.__smokeRafQueue]; window.__smokeRafQueue=[]; queued.forEach(cb=>cb(performance.now())); }"
                    )
                    page.evaluate(
                        "() => { const queued=[...window.__smokeRafQueue]; window.__smokeRafQueue=[]; queued.forEach(cb=>cb(performance.now())); }"
                    )
                    wait_for_condition(page, "document.querySelector('.ai-thinking') !== null", timeout=3000)
                    assert page.locator(".number-cell.optimistic-mark").is_visible()

                    # Reload clears the intentionally stalled test move.
                    page.reload(wait_until="domcontentloaded")
                    wait_for_condition(page, "document.querySelector('#boards').innerHTML.length > 100", timeout=30000)
                    assert page.locator("#welcome-modal").is_hidden()
                    dismiss_first_roller(page)

                    # AI strikes are nonblocking: event strip + visual X box, no modal.
                    page.evaluate(
                        """() => {
                            const previous = structuredClone(state);
                            const next = structuredClone(state);
                            next.boards[1].penalties = (previous.boards[1].penalties || 0) + 1;
                            next.done = false;
                            state = next;
                            recordMoveChanges(previous, next);
                            render();
                            showNewPenalties(previous, next);
                        }"""
                    )
                    assert page.locator("#penalty-modal").count() == 0
                    ai_card = page.locator(".mini-card").first
                    assert ai_card.locator(".mini-penalty-box.used").count() >= 1
                    assert ai_card.locator(".mini-penalty-box.recent-strike").count() == 1
                    assert "takes a strike · −5" in page.locator(".game-events").inner_text()

                    # Human strikes still use the blocking penalty dialog.
                    page.evaluate(
                        """() => {
                            const previous = structuredClone(state);
                            const next = structuredClone(state);
                            next.boards[0].penalties = (previous.boards[0].penalties || 0) + 1;
                            next.done = false;
                            state = next;
                            recordMoveChanges(previous, next);
                            render();
                            showNewPenalties(previous, next);
                        }"""
                    )
                    penalty = page.locator("#penalty-modal")
                    penalty.wait_for(state="visible", timeout=5000)
                    assert "Penalty!" in penalty.inner_text()
                    page.evaluate("state.done=true;gameOverShown=false;showGameOver()")
                    assert page.locator("#penalty-modal").count() == 0
                    game_over = page.locator("#game-over-modal")
                    game_over.wait_for(state="visible", timeout=5000)
                    game_over.get_by_role("button", name="View final scorecards").click()
                    assert game_over.count() == 0

                    # Reload restores authoritative game state after the client-only transition test.
                    page.reload(wait_until="domcontentloaded")
                    wait_for_condition(page, "document.querySelector('#boards').innerHTML.length > 100", timeout=30000)
                    assert page.locator("#welcome-modal").is_hidden()
                    dismiss_first_roller(page)

                    # Dialogs use the signed-in display name instead of generic "You".
                    page.evaluate("() => { verifiedPlayer={name:'dWiGhT'}; setPlayMode('registered'); }")

                    # Passing despite a legal mark and taking a strike uses the styled confirmation dialog.
                    page.evaluate(
                        """() => {
                            state.actor = 0;
                            state.roller = 0;
                            state.phase = state.boards.length;
                            state.active_marks = 0;
                            state.legal = [[0, 6, false]];
                            state.scores = [20, 25, 18, 12];
                            confirmPenaltyPass();
                        }"""
                    )
                    decision = page.locator("#decision-modal")
                    decision.wait_for(state="visible", timeout=5000)
                    assert decision.get_by_text("Take a missed-throw penalty?", exact=True).is_visible()
                    assert "dWiGhT" in decision.inner_text()
                    assert "dWiGhT's score" in decision.inner_text()
                    assert "−5 point penalty" in decision.inner_text()
                    assert decision.get_by_role("button", name="Pass anyway (−5)").is_visible()
                    decision.get_by_role("button", name="Cancel").click()
                    assert decision.is_hidden()

                    # A game-ending second lock shows projected standings in the same styled dialog.
                    page.evaluate(
                        """() => {
                            state.actor = 0;
                            state.roller = 0;
                            state.phase = state.boards.length;
                            state.locks = ['red'];
                            state.white_locks = [];
                            state.legal = [[1, 12, true]];
                            state.boards[0].rows[1] = [2,3,4,5,6];
                            state.boards[1].rows[2] = [12,11,10,9,8,7,6,5,4];
                            confirmLockAction([1,12,true]);
                        }"""
                    )
                    decision.wait_for(state="visible", timeout=5000)
                    assert decision.get_by_text("Lock the Yellow row?", exact=True).is_visible()
                    assert "who can close this row?" in decision.inner_text().lower()
                    assert "dWiGhT" in decision.inner_text()
                    assert "will close if you continue" in decision.inner_text()
                    assert "second locked row" in decision.inner_text()
                    assert "Projected final scores" in decision.inner_text()
                    decision.get_by_role("button", name="Cancel").click()
                    assert decision.is_hidden()

                    # Game Over names the registered player and handles ties correctly.
                    page.evaluate(
                        """() => {
                            state.done = true;
                            state.scores = [84,78,59,53];
                            state.boards.forEach(board => board.penalties = 0);
                            gameOverShown = false;
                            showGameOver();
                        }"""
                    )
                    game_over = page.locator("#game-over-modal")
                    game_over.wait_for(state="visible", timeout=5000)
                    assert "dWiGhT wins!" in game_over.inner_text()
                    assert "dWiGhT: 84" in game_over.inner_text()
                    assert "You wins!" not in game_over.inner_text()
                    assert game_over.locator(".game-end-reason").count() == 0
                    game_over.get_by_role("button", name="View final scorecards").click()
                    assert game_over.count() == 0

                    page.evaluate(
                        """() => {
                            state.scores = [84,84,59,53];
                            state.boards[2].penalties = 4;
                            gameOverShown = false;
                            showGameOver();
                        }"""
                    )
                    game_over.wait_for(state="visible", timeout=5000)
                    second_player = page.evaluate("playerNames[1]")
                    assert f"dWiGhT and {second_player} tie for 1st!" in game_over.inner_text()
                    culprit = page.evaluate("playerNames[2]")
                    assert game_over.locator(".game-end-reason").inner_text() == (
                        f"Game ended: {culprit} reached 4 missed throws (−20 points)."
                    )
                    game_over.get_by_role("button", name="View final scorecards").click()

                    page.evaluate(
                        """() => {
                            state.scores = [50,84,59,53];
                            state.boards[2].penalties = 0;
                            state.boards[0].penalties = 4;
                            gameOverShown = false;
                            showGameOver();
                        }"""
                    )
                    game_over.wait_for(state="visible", timeout=5000)
                    assert f"{second_player} wins!" in game_over.inner_text()
                    assert game_over.locator(".game-end-reason").inner_text() == (
                        "Game ended: dWiGhT reached 4 missed throws (−20 points)."
                    )
                    game_over.get_by_role("button", name="View final scorecards").click()

                    # Guest mode intentionally hides the authenticated identity.
                    page.evaluate(
                        """() => {
                            setPlayMode('guest');
                            state.scores = [84,78,59,53];
                            state.boards[2].penalties = 0;
                            state.boards[0].penalties = 4;
                            gameOverShown = false;
                            showGameOver();
                        }"""
                    )
                    game_over.wait_for(state="visible", timeout=5000)
                    assert "Guest wins!" in game_over.inner_text()
                    assert game_over.locator(".game-end-reason").inner_text() == (
                        "Game ended: Guest reached 4 missed throws (−20 points)."
                    )
                    assert "dWiGhT" not in game_over.inner_text()
                    game_over.get_by_role("button", name="View final scorecards").click()
                    # This smoke session started as Guest and has no real auth cookie; restore that
                    # mode before the final reload so startup resumes the existing guest game.
                    page.evaluate("setPlayMode('guest')")

                    # Rules content is immediately visible without a second disclosure click.
                    page.get_by_role("tab", name="Rules & FAQ").click()
                    rules_panel = page.locator("#section-rules")
                    assert rules_panel.get_by_role("heading", name="Rules & FAQ", exact=True).is_visible()
                    assert rules_panel.locator("details#rules-faq").count() == 0
                    assert rules_panel.get_by_text("White dice (everyone)", exact=True).is_visible()

                    report_help = rules_panel.locator("#report")
                    assert report_help.get_by_role("heading", name="How to report a bug or improvement", exact=True).is_visible()
                    report_link = report_help.get_by_role("link", name="Report it here", exact=True)
                    assert report_link.is_visible()
                    assert report_link.get_attribute("href") == "https://forms.gle/aW5nNFJWVfLQaX287"

                    # Shop exposes the two Amazon affiliate products with disclosure.
                    page.get_by_role("tab", name="SHOP", exact=True).click()
                    shop_panel = page.locator("#section-shop")
                    assert shop_panel.get_by_role("heading", name="SHOP", exact=True).is_visible()
                    assert "As an Amazon Associate" in shop_panel.inner_text()
                    game_link = shop_panel.get_by_role("link", name="Shop Qwixx on Amazon", exact=True)
                    scorecards_link = shop_panel.get_by_role("link", name="Shop scorecards on Amazon", exact=True)
                    assert "B00J57138C?tag=brewwatersolv-20" in game_link.get_attribute("href")
                    assert "B099NT5LZS?tag=brewwatersolv-20" in scorecards_link.get_attribute("href")
                    assert "sponsored" in game_link.get_attribute("rel")
                    page.get_by_role("tab", name="Play", exact=True).click()

                    # About includes project context and clear contact paths.
                    page.get_by_role("tab", name="About", exact=True).click()
                    about_panel = page.locator("#section-about")
                    assert about_panel.get_by_role("heading", name="About Qwixx AI", exact=True).is_visible()
                    assert about_panel.get_by_role("heading", name="Get in Touch", exact=True).is_visible()
                    assert about_panel.get_by_role("link", name="GitHub Repository").is_visible()
                    assert about_panel.get_by_role("link", name="Report an Issue").is_visible()
                    assert about_panel.get_by_role("link", name="LinkedIn Profile").is_visible()
                    page.get_by_role("tab", name="Play", exact=True).click()

                    # AI Stats aggregates the three fixed opponents and supports difficulty filtering.
                    page.evaluate(
                        """() => {
                            const previousFetch = fetch;
                            fetch = async (url, options) => {
                                if (String(url).startsWith('/api/ai-stats')) {
                                    return new Response(JSON.stringify({
                                        difficulty:'all',
                                        games:165,
                                        players:[
                                            {name:'AI-Sir Rolls-a-Lot',games:165,wins:58,losses:101,ties:6,win_rate:35.2,average_score:88.4,highest_score:167,lowest_score:28,average_place:2.18,current_win_streak:1,longest_win_streak:6},
                                            {name:'AI-Dicey McDiceface',games:165,wins:49,losses:109,ties:7,win_rate:29.7,average_score:84.2,highest_score:159,lowest_score:24,average_place:2.39,current_win_streak:0,longest_win_streak:5},
                                            {name:'AI-Count von Qwixx',games:165,wins:43,losses:116,ties:6,win_rate:26.1,average_score:81.7,highest_score:151,lowest_score:19,average_place:2.52,current_win_streak:0,longest_win_streak:4}
                                        ]
                                    }), {status:200,headers:{'Content-Type':'application/json'}});
                                }
                                return previousFetch(url, options);
                            };
                            showTab('ai-stats');
                        }"""
                    )
                    ai_stats = page.locator("#section-ai-stats")
                    ai_stats.get_by_role("heading", name="🤖 AI Overall Statistics", exact=True).wait_for(state="visible", timeout=5000)
                    ai_stats.locator(".ai-stat-card").nth(2).wait_for(state="visible", timeout=5000)
                    assert ai_stats.locator(".ai-stat-card").count() == 3
                    assert ai_stats.get_by_text("AI-Sir Rolls-a-Lot", exact=True).is_visible()
                    assert ai_stats.get_by_text("165 tracked games in this view", exact=True).is_visible()
                    assert ai_stats.get_by_text("35.2%", exact=True).is_visible()

                    # Leaderboard cards use one dominant metric, podium styling, and no repeated table columns.
                    page.evaluate(
                        """() => {
                            const originalFetch = fetch;
                            const players = [
                                {name:'dWiGhT',games:136,wins:26,ties:3,highest_score:181,highest_row_score:78,average_score:102.4,average_place:2.14,longest_win_streak:7,total_points:13926,win_rate:19.1},
                                {name:'Roll Master',games:98,wins:21,ties:2,highest_score:175,highest_row_score:66,average_score:99.8,average_place:2.31,longest_win_streak:5,total_points:9780,win_rate:21.4},
                                {name:'Dice Queen',games:84,wins:19,ties:1,highest_score:169,highest_row_score:55,average_score:104.1,average_place:2.48,longest_win_streak:4,total_points:8744,win_rate:22.6}
                            ];
                            fetch = async (url, options) => {
                                if (String(url).startsWith('/api/leaderboard')) {
                                    return new Response(JSON.stringify({
                                        difficulty:'champion',
                                        minimum_games_for_rates:5,
                                        registered_players:3,
                                        rankings:{
                                            most_wins:players,
                                            highest_score:players,
                                            highest_row_score:players,
                                            total_points:players,
                                            average_score:players,
                                            average_place:players,
                                            longest_win_streak:players,
                                            win_rate:players,
                                            most_games:players
                                        }
                                    }), {status:200,headers:{'Content-Type':'application/json'}});
                                }
                                return originalFetch(url, options);
                            };
                            showTab('leaderboard');
                        }"""
                    )
                    leaderboard = page.locator("#leaderboard")
                    leaderboard.get_by_text("Most wins", exact=True).wait_for(state="visible", timeout=5000)
                    assert leaderboard.locator("table").count() == 0
                    assert leaderboard.locator(".leaderboard-card").count() == 9
                    row_score_card = leaderboard.locator(".leaderboard-card.metric-highest_row_score")
                    assert row_score_card.get_by_text("Highest row score", exact=True).is_visible()
                    assert "78 pts" in row_score_card.locator(".leaderboard-row").first.inner_text()
                    assert "66 pts" in row_score_card.locator(".leaderboard-row").nth(1).inner_text()
                    wins_card = leaderboard.locator(".leaderboard-card.metric-most_wins")
                    assert "🥇" in wins_card.locator(".leaderboard-row").first.inner_text()
                    assert "26 wins" in wins_card.locator(".leaderboard-row").first.inner_text()
                    assert "136 games · 19.1% win rate" in wins_card.locator(".leaderboard-row").first.inner_text()
                    assert wins_card.locator(".leaderboard-row.first").count() == 1
                    assert wins_card.locator(".leaderboard-row.second").count() == 1
                    assert wins_card.locator(".leaderboard-row.third").count() == 1
                    place_card = leaderboard.locator(".leaderboard-card.metric-average_place")
                    assert place_card.get_by_text("Best average place", exact=True).is_visible()
                    assert "2.14 avg place" in place_card.locator(".leaderboard-row").first.inner_text()
                    assert "136 games · 19.1% win rate" in place_card.locator(".leaderboard-row").first.inner_text()
                    streak_card = leaderboard.locator(".leaderboard-card.metric-longest_win_streak")
                    assert streak_card.get_by_text("Longest winning streak", exact=True).is_visible()
                    assert "7 wins" in streak_card.locator(".leaderboard-row").first.inner_text()

                    page.reload(wait_until="domcontentloaded")
                    wait_for_condition(page, "document.querySelector('#boards').innerHTML.length > 100", timeout=30000)
                    assert page.locator("#welcome-modal").is_hidden()
                    dismiss_first_roller(page)
                    assert page.locator("body").inner_text().strip()
                    assert not errors, errors
                finally:
                    browser.close()
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
