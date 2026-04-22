from src.main import get_startup_message


def test_get_startup_message() -> None:
	assert get_startup_message() == "Causal discovery project scaffold is ready."