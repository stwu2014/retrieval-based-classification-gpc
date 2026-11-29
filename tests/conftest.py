def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: loads Qwen3-Embedding-0.6B (~1.2 GB download on first run)"
    )
