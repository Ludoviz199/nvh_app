from dataclasses import dataclass, field


@dataclass
class AppState:
    datasets: list = field(default_factory=list)
    current_dataset_id: str | None = None
    analysis_config: dict = field(default_factory=dict)
    results_config: dict = field(default_factory=dict)
    last_results: dict = field(default_factory=dict)