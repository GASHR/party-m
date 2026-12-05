"""Configuración centralizada de logs para trazabilidad de la ejecución."""

import logging
from pathlib import Path


def configure_logging(log_dir: str | Path) -> Path:
    """Configura consola y archivo sin duplicar handlers en pruebas."""
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "pipeline.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    # Matplotlib emite avisos informativos que no aportan a la bitácora del proyecto.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    return log_path
