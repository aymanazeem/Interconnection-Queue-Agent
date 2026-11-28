import pytest

from src.config import (
    PLACEHOLDER_API_KEY,
    REPO_ROOT,
    Settings,
    require_key_for_paid_run,
    settings,
    token_cost,
)

# every setting .env.example mentions, cleared so a developer's shell cannot change the result.
EXAMPLE_ENV_NAMES = [
    "OPENAI_API_KEY",
    "DRY_RUN",
    "PJM_API_KEY",
    "OPENAI_CHAT_MODEL",
    "OPENAI_EXTRACT_MODEL",
    "OPENAI_EMBED_MODEL",
    "MAX_PDFS",
]


def test_settings_instance_is_available() -> None:
    assert isinstance(settings, Settings)


def test_model_names_are_non_empty() -> None:
    assert settings.chat_model
    assert settings.extract_model
    assert settings.embed_model


def test_all_paths_sit_under_the_data_root() -> None:
    data_root = settings.data_dir
    paths = [
        settings.queue_raw_dir,
        settings.lbnl_workbook_path,
        settings.pdf_raw_dir,
        settings.processed_dir,
        settings.queue_db_path,
        settings.vectors_dir,
        settings.chroma_dir,
        settings.fixtures_dir,
        settings.sample_queue_csv,
        settings.sample_study_pdf,
    ]
    for path in paths:
        assert data_root in path.parents


def test_dry_run_defaults_to_true(monkeypatch: pytest.MonkeyPatch) -> None:
    # a fresh clone must not spend money. clearing the env and skipping .env asserts the
    # built in default rather than whatever the developer has set locally.
    monkeypatch.delenv("DRY_RUN", raising=False)
    assert Settings(_env_file=None).dry_run is True


def test_max_pdfs_defaults_to_twenty_five(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_PDFS", raising=False)
    assert Settings(_env_file=None).max_pdfs == 25


def test_a_dotenv_in_the_working_directory_is_ignored(monkeypatch, tmp_path) -> None:
    # settings read the .env at the repo root, so running from elsewhere changes nothing.
    monkeypatch.delenv("MAX_PDFS", raising=False)
    (tmp_path / ".env").write_text("MAX_PDFS=987654\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().max_pdfs != 987654


def test_a_copied_env_example_is_a_dry_run_with_no_key_and_the_default_models(monkeypatch) -> None:
    for name in EXAMPLE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    example = Settings(_env_file=REPO_ROOT / ".env.example")
    defaults = Settings(_env_file=None)
    assert example.openai_api_key == PLACEHOLDER_API_KEY
    assert example.dry_run is True
    assert example.pjm_api_key == ""
    for field in ("chat_model", "extract_model", "embed_model", "max_pdfs"):
        assert getattr(example, field) == getattr(defaults, field)


def test_a_blank_override_keeps_the_default(monkeypatch, tmp_path) -> None:
    # uncommenting an empty line in .env.example must not set a model name to "".
    for name in EXAMPLE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_CHAT_MODEL=\nMAX_PDFS=\nDRY_RUN=\n")
    loaded = Settings(_env_file=env_file)
    assert loaded.chat_model == Settings(_env_file=None).chat_model
    assert loaded.max_pdfs == 25
    assert loaded.dry_run is True


@pytest.mark.parametrize("key", ["", PLACEHOLDER_API_KEY])
def test_a_paid_run_without_a_real_key_stops_before_it_starts(monkeypatch, key) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", key)
    with pytest.raises(SystemExit, match="no real OpenAI key"):
        require_key_for_paid_run()


def test_a_dry_run_or_a_real_key_may_proceed(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(settings, "openai_api_key", "")
    require_key_for_paid_run()
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "a-real-looking-key")
    require_key_for_paid_run()


def test_output_dirs_exist_after_load() -> None:
    # config creates these on load so other modules do not have to.
    assert settings.processed_dir.is_dir()
    assert settings.vectors_dir.is_dir()


def test_search_k_reads_at_least_as_wide_as_extraction_retrieval() -> None:
    # the narrative search tool answers open ended questions, so it should not retrieve narrower
    # than the focused extraction pass.
    assert settings.search_k >= settings.retrieval_k


def test_token_cost_reads_the_price_from_the_model_table() -> None:
    assert token_cost("gpt-4.1-mini", 1_000_000, 0) == pytest.approx(0.40)
    assert token_cost("gpt-4.1-mini", 0, 1_000_000) == pytest.approx(1.60)


def test_token_cost_raises_for_a_model_with_no_listed_price() -> None:
    with pytest.raises(KeyError):
        token_cost("some-unlisted-model", 100, 100)


def test_every_configured_model_has_a_price() -> None:
    # each model the pipeline actually runs must be priced, so cost reporting never guesses.
    for model in (settings.chat_model, settings.extract_model, settings.embed_model):
        assert token_cost(model, 1, 1) >= 0
