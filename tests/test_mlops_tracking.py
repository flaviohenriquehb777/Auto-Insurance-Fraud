from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quilha import mlops


class _LoggerFake:
    """Captura as chamadas de `report_scalar` de um logger do ClearML."""

    def __init__(self) -> None:
        self.chamadas: list[dict] = []

    def report_scalar(self, **kwargs) -> None:
        self.chamadas.append(kwargs)


class _TarefaFake:
    """Task do ClearML mínima, suficiente para exercitar a injeção do `Registro`."""

    def __init__(self) -> None:
        self.id = "task-teste"
        self.logger = _LoggerFake()
        self.parametros: list[dict] = []
        self.artefatos: list[tuple[str, str, bool, bool]] = []
        self.tags: list[str] = []

    def get_logger(self) -> _LoggerFake:
        return self.logger

    def set_parameters(self, parametros: dict) -> None:
        self.parametros.append(parametros)

    def upload_artifact(
        self, name: str, artifact_object: str, wait_on_upload: bool = False
    ) -> None:
        self.artefatos.append(
            (name, artifact_object, wait_on_upload, Path(artifact_object).is_file())
        )

    def set_tags(self, tags: list[str]) -> None:
        self.tags.extend(tags)


def test_tracking_usa_clearml_com_credenciais(monkeypatch) -> None:
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "acesso-de-teste")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "segredo-de-teste")
    monkeypatch.setattr(mlops, "_AVISO_EMITIDO", False)

    uri, local = mlops.configurar_tracking()

    assert uri == mlops.MODO_CLEARML
    assert local is False


def test_tracking_cai_no_sqlite_sem_credenciais(monkeypatch) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.setattr(mlops, "_mlflow", lambda: object())
    monkeypatch.setattr(mlops, "_AVISO_EMITIDO", False)

    with pytest.warns(UserWarning, match="ClearML"):
        uri, local = mlops.configurar_tracking()

    assert uri == f"sqlite:///{mlops.ARQUIVO_TRACKING_LOCAL.as_posix()}"
    assert local is True


def test_setup_clearml_degrada_sem_pacote(monkeypatch) -> None:
    """Fail-open: sem o pacote `clearml`, devolve `None` e avisa, sem levantar exceção."""
    import builtins

    importador_original = builtins.__import__

    def importador_falso(nome, *args, **kwargs):
        if nome == "clearml":
            raise ImportError("clearml ausente no ambiente de teste")
        return importador_original(nome, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importador_falso)
    monkeypatch.setattr(mlops, "_AVISO_EMITIDO", False)

    with pytest.warns(UserWarning, match="ClearML indisponível"):
        assert mlops.setup_clearml("task-de-teste") is None


def test_registro_escreve_na_task_clearml() -> None:
    tarefa = _TarefaFake()
    registro = mlops.Registro(ativa=True, uri="clearml:teste", clearml=tarefa)

    assert registro.referencia_tracking == "clearml:task-teste"
    registro.log_parametros({"capacidade": 900})
    registro.log_metricas({"roc_auc": 0.5}, prefixo="cv_")
    registro.log_artefato("reports/figures/05_01.png")

    assert tarefa.parametros == [{"capacidade": 900}]
    assert tarefa.logger.chamadas[0]["series"] == "cv_roc_auc"
    assert tarefa.logger.chamadas[0]["value"] == 0.5
    assert tarefa.artefatos == [("05_01.png", "reports/figures/05_01.png", True, False)]


def test_referencia_tracking_identifica_backend() -> None:
    registro_mlflow = mlops.Registro(
        ativa=True,
        uri="sqlite:///mlflow.db",
        run_id="run-teste",
    )

    assert registro_mlflow.referencia_tracking == "mlflow:run-teste"
    assert mlops.Registro(ativa=False, uri="sem-mlflow").referencia_tracking is None


def test_uploads_temporarios_esperam_conclusao() -> None:
    tarefa = _TarefaFake()
    registro = mlops.Registro(ativa=True, uri="clearml:teste", clearml=tarefa)

    registro.log_json({"resultado": 1}, "resultado.json")
    registro.log_pipeline({"modelo": "teste"}, exemplo_cru=None)

    assert [item[0] for item in tarefa.artefatos] == ["resultado.json", "pipeline"]
    assert all(item[2] and item[3] for item in tarefa.artefatos)


def test_registro_anexa_metricas_resumo_ao_modelo_clearml(monkeypatch) -> None:
    class _ModeloFake:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.metricas: list[tuple[str, float]] = []
            self.tags: list[str] = []
            self.pesos_existiam = False

        def update_weights(self, weights_filename: str) -> None:
            self.pesos_existiam = Path(weights_filename).is_file()

        def report_single_value(self, name: str, value: float) -> None:
            self.metricas.append((name, value))

        def set_tags(self, tags: list[str]) -> None:
            self.tags.extend(tags)

    modelos: list[_ModeloFake] = []

    def criar_modelo(**kwargs) -> _ModeloFake:
        modelo = _ModeloFake(**kwargs)
        modelo.id = "modelo-teste"
        modelos.append(modelo)
        return modelo

    monkeypatch.setitem(
        sys.modules, "clearml", SimpleNamespace(OutputModel=criar_modelo)
    )
    registro = mlops.Registro(
        ativa=True,
        uri="clearml:teste",
        clearml=_TarefaFake(),
        pipeline_objeto={"pipeline": "campeao"},
    )

    model_id = registro.registrar_modelo(
        "campeao",
        metricas_resumo={
            "ROC AUC (holdout)": 0.9366,
            "Resultado líquido @900 (R$)": 3_731_700.0,
        },
    )

    assert model_id == "modelo-teste"
    assert modelos[0].pesos_existiam
    assert modelos[0].metricas == [
        ("ROC AUC (holdout)", 0.9366),
        ("Resultado líquido @900 (R$)", 3_731_700.0),
    ]


def test_registro_inativo_e_noop() -> None:
    registro = mlops.Registro(ativa=False, uri="sem-mlflow")

    registro.log_parametros({"a": 1})
    registro.log_metricas({"b": 2.0})
    registro.log_artefato("x")
    registro.log_json({"y": 1}, "y.json")

    assert registro.registrar_modelo("nome") is None
