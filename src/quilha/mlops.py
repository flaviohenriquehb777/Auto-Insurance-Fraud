"""Infraestrutura de MLOps da Fase 4 (CRISP-DM) — tracking com degradação limpa.

Regra de ouro deste módulo: **o treino nunca pode quebrar por causa do tracking**.
O destino remoto é o **ClearML** (uma Task por run), quando há credenciais no
ambiente; sem elas — ou se o ClearML não estiver disponível — cai para o
armazenamento local do **MLflow** em `mlflow.db` e o notebook segue até o fim.
É o pré-requisito do notebook consolidado, que a equipe vai executar sem token
nenhum.

O que mora aqui
---------------
* `experimento()`  — nome único do experimento da fase (`quilha-fraude-fase4`).
* `nome_run(...)`  — convenção `<familia>__<config>__seed<seed>`.
* `contexto_run(...)` — *context manager* que abre (ou finge abrir) uma run e devolve um
  `Registro` com métodos de logging. Com o tracking desligado, é tudo no-op.
* `reprodutibilidade()` — hash do `uv.lock` e commit curto do git.

Segurança e reprodutibilidade
-----------------------------
As credenciais são lidas **apenas** de variáveis de ambiente
(`CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`) — nunca em código, nunca no
repositório. No modo local, o MLflow usa o SQLite da raiz do projeto. O Pipeline
logado é sempre o objeto **inteiro** (`preparo + imputacao + modelo`), que é o que
o app carrega; a assinatura é inferida sobre o chamado CRU.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quilha.dados import RAIZ_PROJETO

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
EXPERIMENTO = "quilha-fraude-fase4"
# Nome do projeto no ClearML == nome do repositório GitHub (mesmo workspace).
PROJETO_CLEARML = "Auto-Insurance-Fraud"
MODO_CLEARML = "clearml"
ARQUIVO_TRACKING_LOCAL = RAIZ_PROJETO / "mlflow.db"
PASTA_ARTEFATOS_LOCAL = RAIZ_PROJETO / "mlartifacts"
VARIAVEIS_CLEARML = (
    "CLEARML_API_ACCESS_KEY",
    "CLEARML_API_SECRET_KEY",
)

_AVISO_EMITIDO = False


# ---------------------------------------------------------------------------
# Ambiente e nomes
# ---------------------------------------------------------------------------
def _mlflow():
    """Importa o `mlflow` só quando é usado; devolve `None` se não estiver instalado."""
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def credenciais_presentes() -> bool:
    """`True` quando as credenciais do ClearML estão preenchidas no ambiente."""
    return all(os.environ.get(nome) for nome in VARIAVEIS_CLEARML)


def experimento() -> str:
    """Nome do experimento da Fase 4 no MLflow (todos os runs ficam sob ele)."""
    return EXPERIMENTO


def nome_run(familia: str, config: str, seed: int) -> str:
    """Convenção única de nome de run: `<familia>__<config>__seed<seed>`."""
    return f"{familia}__{config}__seed{seed}"


def _avisar(mensagem: str) -> None:
    """Emite o aviso de degradação uma única vez por processo."""
    global _AVISO_EMITIDO
    if not _AVISO_EMITIDO:
        warnings.warn(mensagem, stacklevel=2)
        _AVISO_EMITIDO = True


def _uri_local() -> str:
    """URI do MLflow no armazenamento local (SQLite na raiz do projeto)."""
    return f"sqlite:///{ARQUIVO_TRACKING_LOCAL.as_posix()}"


def setup_clearml(task_name: str, project_name: str = PROJETO_CLEARML) -> Any | None:
    """Inicializa uma Task do ClearML; devolve `None` se indisponível.

    Nunca levanta exceção: um ambiente sem `~/clearml.conf`, sem credenciais ou
    sem o pacote instalado não pode derrubar o treino — apenas deixa de publicar
    no ClearML (fail-open), e o chamador decide cair para o MLflow local.
    """
    try:
        from clearml import Task

        return Task.init(project_name=project_name, task_name=task_name)
    except Exception as erro:  # noqa: BLE001 - dependemos do ambiente/credenciais
        _avisar(f"ClearML indisponível ({erro!r}); seguindo com o tracking local.")
        return None


def configurar_tracking() -> tuple[str, bool]:
    """Define o destino do tracking: ClearML (remoto) ou MLflow local (SQLite).

    Devolve `(uri, local)`. Com as credenciais do ClearML no ambiente, devolve
    `("clearml", False)` — a run vira uma **Task remota**. Sem elas, aponta o
    MLflow para o SQLite local (`sqlite:///mlflow.db`) e devolve `(uri, True)`.
    Nunca levanta exceção: sem `mlflow` instalado devolve `("sem-mlflow", True)` e
    o treino continua com o logging desligado.

    O fallback local usa **SQLite** (`sqlite:///mlflow.db`) e não o `./mlruns`: o MLflow
    3.x colocou o *file store* em modo de manutenção, e só o backend de banco habilita os
    recursos atuais — inclusive o Model Registry com *alias*, que esta fase exige.
    """
    if credenciais_presentes():
        return MODO_CLEARML, False

    if _mlflow() is None:
        _avisar(
            "Pacote `mlflow` não instalado e sem credenciais do ClearML: o tracking "
            "está desligado. O treino segue normalmente (instale o grupo `mlops` para "
            "registrar as runs)."
        )
        return "sem-mlflow", True

    _avisar(
        "Credenciais do ClearML ausentes (CLEARML_API_ACCESS_KEY/SECRET_KEY): "
        "gravando as runs localmente em `mlflow.db`, na raiz do projeto. "
        "O treino segue normalmente."
    )
    return _uri_local(), True


def reprodutibilidade() -> dict[str, str]:
    """Hash do `uv.lock` e commit curto do git — sem isso a run não é reproduzível."""
    dados: dict[str, str] = {}
    lock = RAIZ_PROJETO / "uv.lock"
    if lock.exists():
        dados["uv_lock_sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
    commit = _commit_git()
    if commit:
        dados["git_commit"] = commit
    return dados


def _commit_git() -> str | None:
    """Commit curto do HEAD, ou `None` se não houver repositório/commit."""
    try:
        saida = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=RAIZ_PROJETO,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return saida.stdout.strip() or None


# ---------------------------------------------------------------------------
# Handle de logging devolvido pelo contexto_run
# ---------------------------------------------------------------------------
def _parametro_logavel(valor: Any) -> str | int | float | bool:
    """MLflow aceita só escalar; o resto vira texto (ex.: `class_weight=None`)."""
    if isinstance(valor, str | int | float | bool):
        return valor
    return str(valor)


@dataclass
class Registro:
    """Handle de logging de uma run. Com `ativa=False`, todo método é no-op.

    Existe para o notebook não precisar de `if` nenhum em volta do logging: com ou sem
    credencial, o código do treino é idêntico. Quando a run é uma Task do ClearML,
    os métodos escrevem nos objetos do SDK; caso contrário, no MLflow local.
    """

    ativa: bool
    uri: str
    run_id: str | None = None
    mlflow: Any | None = None
    motivo: str | None = None
    model_id: str | None = None
    clearml: Any | None = None
    pipeline_objeto: Any | None = None

    @property
    def referencia_tracking(self) -> str | None:
        """Devolve um identificador de run explícito quanto ao backend."""
        if self.clearml is not None:
            id_tarefa = getattr(self.clearml, "id", None)
            return f"clearml:{id_tarefa}" if id_tarefa else None
        if self.run_id:
            return f"mlflow:{self.run_id}"
        return None

    def log_parametros(self, parametros: dict) -> None:
        if not self.ativa:
            return
        convertidos = {k: _parametro_logavel(v) for k, v in parametros.items()}
        if self.clearml is not None:
            with contextlib.suppress(Exception):
                self.clearml.set_parameters(convertidos)
        elif self.mlflow is not None:
            self.mlflow.log_params(convertidos)

    def log_metricas(self, metricas: dict, prefixo: str = "") -> None:
        if not self.ativa:
            return
        validas = {k: float(v) for k, v in metricas.items() if v is not None}
        if self.clearml is not None:
            logger = self.clearml.get_logger()
            for nome, valor in validas.items():
                with contextlib.suppress(Exception):
                    logger.report_scalar(
                        title="metricas",
                        series=f"{prefixo}{nome}",
                        value=valor,
                        iteration=0,
                    )
        elif self.mlflow is not None:
            self.mlflow.log_metrics({f"{prefixo}{k}": v for k, v in validas.items()})

    def log_artefato(self, caminho: Path | str) -> None:
        if not self.ativa:
            return
        if self.clearml is not None:
            with contextlib.suppress(Exception):
                self.clearml.upload_artifact(
                    name=Path(caminho).name,
                    artifact_object=str(caminho),
                    wait_on_upload=True,
                )
        elif self.mlflow is not None:
            self.mlflow.log_artifact(str(caminho))

    def log_json(self, objeto: Any, nome: str) -> None:
        """Grava um objeto (tabela, dicionário) como artefato JSON da run."""
        if not self.ativa:
            return
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / nome
            destino.write_text(
                json.dumps(objeto, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
            if self.clearml is not None:
                with contextlib.suppress(Exception):
                    self.clearml.upload_artifact(
                        name=nome,
                        artifact_object=str(destino),
                        wait_on_upload=True,
                    )
            elif self.mlflow is not None:
                self.mlflow.log_artifact(str(destino))

    def log_pipeline(self, pipeline, exemplo_cru) -> str | None:
        """Loga o Pipeline **inteiro** com assinatura inferida sobre o chamado CRU.

        `exemplo_cru` é um DataFrame de uma linha com as 15 colunas que o app envia
        (as 17 do CSV menos `fraude` e `valor_indenizado`). Devolve a URI do modelo
        logado, ou `None` se o tracking estiver desligado.

        No MLflow, a serialização é em `cloudpickle` de propósito: o Pipeline atravessa
        sklearn, XGBoost, LightGBM e uma `FunctionTransformer` com função nossa
        (`quilha.preparacao.preparar`). O `skops` — padrão do MLflow 3 — exige declarar
        cada tipo como confiável e travaria a cada família de modelo nova; o cloudpickle
        é o formato estável para Pipeline heterogêneo e tem o mesmo nível de confiança do
        `pipeline_fraude.joblib` que o projeto já versiona. No ClearML, o Pipeline é
        anexado como artefato da Task (o registro do modelo fica em `registrar_modelo`).
        """
        if not self.ativa:
            return None

        if self.clearml is not None:
            import joblib

            with tempfile.TemporaryDirectory() as tmp:
                destino = Path(tmp) / "pipeline.joblib"
                joblib.dump(pipeline, destino)
                with contextlib.suppress(Exception):
                    self.clearml.upload_artifact(
                        name="pipeline",
                        artifact_object=str(destino),
                        wait_on_upload=True,
                    )
            self.pipeline_objeto = pipeline
            return "pipeline"

        from mlflow.models import infer_signature

        assinatura = infer_signature(exemplo_cru, pipeline.predict_proba(exemplo_cru)[:, 1])
        info = self.mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="pipeline",
            signature=assinatura,
            input_example=exemplo_cru,
            serialization_format="cloudpickle",
        )
        # O MLflow 3 devolve um `ModelInfo`; o `model_id` permite registrar o modelo por
        # `models:/<id>`, que é mais estável que `runs:/<id>/pipeline`: o modelo mora como
        # LoggedModel e não como artefato da run.
        self.model_id = getattr(info, "model_id", None)
        if self.model_id:
            return f"models:/{self.model_id}"
        return f"runs:/{self.run_id}/pipeline"

    def registrar_modelo(
        self,
        nome_registrado: str,
        descricao: str | None = None,
        tags: dict | None = None,
        alias: str = "champion",
        metricas_resumo: dict[str, float] | None = None,
    ) -> str | None:
        """Registra o Pipeline no Model Registry e aplica o alias (ex.: `champion`).

        `metricas_resumo` é anexado ao OutputModel no ClearML para consulta direta;
        no detalhe, as métricas completas continuam registradas na Task.

        No MLflow usa **alias**, não *stages* — stages estão descontinuados. No ClearML
        publica um `OutputModel`. Se o registro falhar, emite aviso e devolve `None`: o
        `.joblib` já está logado como artefato e o treino segue.
        """
        if not self.ativa:
            return None

        if self.clearml is not None:
            return self._registrar_modelo_clearml(
                nome_registrado, descricao, tags, alias, metricas_resumo
            )

        # `models:/<id>` primeiro, por ser mais estável; `runs:/.../pipeline` fica como
        # reserva para backends que resolvem o modelo pelo artefato da run.
        alvos = [f"runs:/{self.run_id}/pipeline"]
        if self.model_id:
            alvos.insert(0, f"models:/{self.model_id}")

        try:
            versao = None
            for alvo in alvos:
                try:
                    versao = self.mlflow.register_model(alvo, nome_registrado)
                    break
                except Exception:  # noqa: BLE001 - cai para o próximo alvo de registro
                    if alvo == alvos[-1]:
                        raise
            cliente = self.mlflow.MlflowClient()
            if descricao:
                cliente.update_model_version(nome_registrado, versao.version, description=descricao)
            if tags:
                for chave, valor in tags.items():
                    cliente.set_model_version_tag(
                        nome_registrado, versao.version, chave, str(valor)
                    )
            if alias:
                cliente.set_registered_model_alias(nome_registrado, alias, versao.version)
        except Exception as erro:  # noqa: BLE001 - registry indisponível não pode derrubar o treino
            _avisar(f"Model Registry indisponível ({erro!r}); o Pipeline segue logado na run.")
            return None
        return versao.version

    def _registrar_modelo_clearml(
        self,
        nome_registrado: str,
        descricao: str | None,
        tags: dict | None,
        alias: str,
        metricas_resumo: dict[str, float] | None,
    ) -> str | None:
        """Publica o Pipeline como `OutputModel` do ClearML.

        `OutputModel.update_weights()` **move** o arquivo (apaga o original!). Por isso
        serializamos o Pipeline numa cópia temporária e removemos o temp no fim.
        """
        if self.pipeline_objeto is None:
            return None
        import joblib

        temp_dir = tempfile.mkdtemp(prefix="clearml_modelo_")
        try:
            from clearml import OutputModel

            copia = Path(temp_dir) / "pipeline.joblib"
            joblib.dump(self.pipeline_objeto, copia)
            modelo = OutputModel(task=self.clearml, name=nome_registrado, framework="scikit-learn")
            modelo.update_weights(weights_filename=str(copia))
            for nome, valor in (metricas_resumo or {}).items():
                try:
                    valor_numerico = float(valor)
                    if math.isfinite(valor_numerico):
                        modelo.report_single_value(name=nome, value=valor_numerico)
                except (TypeError, ValueError):
                    continue
                except Exception as erro:  # noqa: BLE001 - falha de logging não invalida o modelo
                    _avisar(
                        f"Métrica {nome!r} não foi anexada ao modelo ClearML "
                        f"({erro!r}); o registro do Pipeline continua válido."
                    )
            rotulos = [f"{chave}={valor}" for chave, valor in (tags or {}).items()]
            if alias:
                rotulos.append(f"alias={alias}")
            if descricao:
                rotulos.append(descricao)
            if rotulos:
                with contextlib.suppress(Exception):
                    modelo.set_tags(rotulos)
            return modelo.id
        except Exception as erro:  # noqa: BLE001 - registry indisponível não derruba o treino
            _avisar(
                f"Model Registry do ClearML indisponível ({erro!r}); o Pipeline segue "
                "logado como artefato da Task."
            )
            return None
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------
def _garantir_experimento(mlflow, local: bool) -> None:
    """Cria o experimento da fase se ainda não existir e o seleciona.

    No modo local, fixa o diretório de artefatos na raiz do projeto para o resultado não
    depender do diretório de onde o notebook foi aberto.
    """
    if mlflow.get_experiment_by_name(EXPERIMENTO) is not None:
        mlflow.set_experiment(EXPERIMENTO)
        return

    if local:
        PASTA_ARTEFATOS_LOCAL.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(EXPERIMENTO, artifact_location=PASTA_ARTEFATOS_LOCAL.as_uri())
    else:
        mlflow.create_experiment(EXPERIMENTO)
    mlflow.set_experiment(EXPERIMENTO)


@contextmanager
def contexto_run(
    nome: str, parametros: dict | None = None, tags: dict | None = None
) -> Iterator[Registro]:
    """Abre uma run de tracking (ou finge abrir) e garante o fechamento no fim.

    Com credenciais do ClearML, a run é uma **Task remota**; se o ClearML não subir,
    degrada para o MLflow local. Sem credencial — ou sem `mlflow` instalado — devolve um
    `Registro` inativo: o corpo do `with` roda igual e o treino nunca quebra por causa do
    tracking.
    """
    uri, local = configurar_tracking()

    if uri == MODO_CLEARML:
        tarefa = setup_clearml(nome)
        if tarefa is not None:
            registro = Registro(
                ativa=True, uri=f"clearml:{getattr(tarefa, 'id', '')}", clearml=tarefa
            )
            if tags:
                with contextlib.suppress(Exception):
                    tarefa.set_tags([f"{chave}={valor}" for chave, valor in tags.items()])
            if parametros:
                registro.log_parametros(parametros)
            registro.log_parametros(reprodutibilidade())
            try:
                yield registro
            finally:
                with contextlib.suppress(Exception):
                    tarefa.close()
            return
        # Fail-open: o ClearML não subiu; cai para o MLflow local.
        uri, local = _uri_local(), True

    mlflow = _mlflow()
    if mlflow is None:
        yield Registro(ativa=False, uri="sem-mlflow", motivo="pacote mlflow ausente")
        return

    mlflow.set_tracking_uri(uri)
    _garantir_experimento(mlflow, local)
    with mlflow.start_run(run_name=nome) as run:
        registro = Registro(ativa=True, uri=uri, run_id=run.info.run_id, mlflow=mlflow)
        if tags:
            mlflow.set_tags(tags)
        if parametros:
            registro.log_parametros(parametros)
        registro.log_parametros(reprodutibilidade())
        yield registro
