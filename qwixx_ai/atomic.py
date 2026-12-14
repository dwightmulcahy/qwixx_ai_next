"""Install a checkpoint only after its complete contents reach disk."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


@contextmanager
def atomic_checkpoint(destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".checkpoint-",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
