# app/main.py
from pathlib import Path

from app.workflows.import_workflow import import_measurement


def main() -> None:
    sample = Path("example.mat")
    if sample.exists():
        measurement = import_measurement(sample)
        print(f"Formato: {measurement.format_name}")
        print(f"Segnali trovati: {list(measurement.signals.keys())}")


if __name__ == "__main__":
    main()


    # def main() -> None:
    # sample = Path("example.mat")
    # if sample.exists():
    #     measurement = import_measurement(sample)
    #     print(...)