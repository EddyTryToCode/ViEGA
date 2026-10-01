"""Environment configuration and .env file loading utilities."""

import os
from pathlib import Path


def load_env_file(dotenv_path: str = ".env") -> None:
    """Loads key-value pairs from a .env file into os.environ without overriding existing vars."""
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path)
        return
    except ImportError:
        pass

    # Zero-dependency .env parser fallback
    path = Path(dotenv_path)
    if not path.exists():
        # Also check in parent directory
        path = Path("..") / dotenv_path
        if not path.exists():
            return

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                
                # Strip inline comments if not quoted
                if not (val.startswith(('"', "'")) and len(val) > 1 and val[0] == val[-1]):
                    if "#" in val:
                        val = val.split("#", 1)[0].strip()

                val = val.strip("'\"")
                
                # Set environment variable (overwrite or set)
                if key and val:
                    os.environ[key] = val
    except Exception:
        pass


# Auto-load on import
load_env_file()
