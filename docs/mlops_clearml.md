# Runbook — ClearML (tracking de experimentos)

**Projeto:** Detecção de fraude em sinistros de automóvel — Quilha Seguros
**Objetivo:** enviar as runs das fases (experimento `quilha-fraude-fase4`) para o ClearML,
mantendo a degradação limpa — sem credencial, o treino continua rodando no MLflow local
(SQLite em `mlflow.db`).

> **Caminho padrão, sem PowerShell:** o treino roda no **GitHub Actions**
> ([`.github/workflows/mlops.yml`](../.github/workflows/mlops.yml)), disparado por
> `workflow_dispatch`. As credenciais do ClearML vivem **somente** em
> `Settings → Secrets and variables → Actions`. O passo a passo manual continua
> disponível abaixo apenas para **desenvolvimento local**.

---

## Antes de tudo: quem faz o quê

ClearML, GitHub Secrets e GitHub Actions são ferramentas diferentes, com trabalhos
diferentes. Confundir as três é o erro mais comum:

| Ferramenta | Para que serve | Papel neste projeto |
|---|---|---|
| **ClearML** | Servidor de tracking na nuvem (Tasks, métricas, artefatos) | **Destino** das runs |
| **GitHub Secrets** | Guardar credenciais para o CI | **Onde as chaves vivem** — nunca no código, nunca no PowerShell |
| **GitHub Actions** | Rodar código automaticamente no runner | **Executa os notebooks 04 → 05 → 06** e publica no ClearML |

### Aviso técnico que muda o planejamento

O ClearML **não sincroniza runs entre servidores**. As runs já gravadas no `mlflow.db`
local (ou em qualquer outro backend) **não sobem sozinhas** para o ClearML. Levar
histórico existente exige **re-executar** o código com as credenciais do ClearML no
ambiente — o que o `mlops.yml` faz no runner, a cada disparo.

---

## Como o código decide o destino

`quilha.mlops.configurar_tracking()` lê duas variáveis de ambiente. Com as **duas**
preenchidas, a run vira uma **Task remota** do ClearML e o MLflow local não é tocado;
sem elas, cai no SQLite local (`sqlite:///mlflow.db`).

- `CLEARML_API_ACCESS_KEY`
- `CLEARML_API_SECRET_KEY`

O `mlops.yml` preenche as duas de dois modos complementares: grava o `~/clearml.conf`
(o SDK lê esse arquivo) **e** exporta as variáveis via `$GITHUB_ENV` (é `credenciais_presentes()`
que decide o destino). Os hosts do ClearML hospedado já vão no `~/clearml.conf`.

As credenciais nunca devem aparecer no código, no Git ou em variáveis persistentes do
Windows (`User`/`Machine`) — variáveis persistentes são herdadas por outros projetos e
podem enviar runs ao servidor/projeto errado.

O projeto de destino é fixado em `quilha.mlops.PROJETO_CLEARML`
(`Auto-Insurance-Fraud`), o mesmo workspace do ClearML.

---

## Caminho recomendado — GitHub Actions (sem PowerShell)

### Configuração (uma única vez)

1. Acesse `app.clear.ml` → Perfil → **Settings → Workspace → API Credentials** →
   **Create new credentials** (nome sugerido: `quilha-tracking`).
2. Copie **Access Key** e **Secret Key** (o valor não é reexibido).
3. No repositório: **Settings → Secrets and variables → Actions → New repository secret**
   e cadastre os dois segredos, com estes nomes exatos:
   - `CLEARML_API_ACCESS_KEY`
   - `CLEARML_API_SECRET_KEY`

### Execução

4. Em **Actions**, selecione **MLOps — Treinar e publicar (ClearML)** → **Run workflow**.
5. O job executa, no runner do GitHub:
   - `uv sync --frozen --all-groups`;
   - a etapa **Configure ClearML** (gera `~/clearml.conf` e exporta as variáveis);
   - **Confirmação do destino** (`configurar_tracking()` deve devolver `clearml`; falha rápido se os segredos faltarem);
   - o notebook **04** (treino do campeão) via `jupytext --to notebook --execute`;
   - a **restauração do artefato auditado congelado** (`git checkout -- models reports`): as
     fases 5 e 6 auditam o release, não o modelo recém-treinado no runner;
   - os notebooks **05 → 06** (auditoria) via `jupytext --to notebook --execute`;
   - a publicação das saídas do run como **artefato do Actions** (`notebooks/executed/`, `reports/`).

   O CI **não** commita esses arquivos: o artefato auditado `models/pipeline_fraude.joblib`
   (hash e números fixados nos testes) é **congelado**, e o retreino no runner serve para
   popular o ClearML — não para trocar o artefato auditado. A restauração intermediária
   garante que a auditoria das fases 5 e 6 rode sempre sobre esse release.
6. Confirme as Tasks em `app.clear.ml`, no projeto `Auto-Insurance-Fraud` — parâmetros,
   métricas completas e artefatos ficam anexados à Task. O Pipeline campeão aparece como
   `OutputModel`, com um resumo do holdout em `MODELS → SCALARS` (ROC AUC, PR AUC,
   precisão@900, fraudes capturadas@900 e resultado líquido@900).

Se os segredos não estiverem cadastrados, o job **falha de imediato** com uma mensagem
apontando `Settings → Secrets and variables → Actions` (em vez de cair silenciosamente no
MLflow local).

---

## Caminho local — desenvolvimento (opcional)

Só use isto para rodar na própria máquina. O caminho recomendado acima não exige nada disto.

### Parte 1 — Variáveis de ambiente (somente no terminal deste projeto)

1. Abra um PowerShell na raiz do repositório e defina as variáveis apenas para essa
   sessão. Não use `[Environment]::SetEnvironmentVariable(..., 'User')`.

   ```powershell
   $env:CLEARML_API_ACCESS_KEY = Read-Host 'Access Key do ClearML'
   $secretSeguro = Read-Host 'Secret Key do ClearML' -AsSecureString
   $secretPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secretSeguro)
   try {
       $env:CLEARML_API_SECRET_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($secretPtr)
   } finally {
       [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($secretPtr)
       $secretSeguro.Dispose()
   }
   Remove-Variable secretSeguro, secretPtr
   ```

2. Configure os hosts do ClearML hospedado na mesma sessão:

   ```powershell
   $protocolo = 'https://'
   $env:CLEARML_API_HOST = $protocolo + 'api.clear.ml'
   $env:CLEARML_WEB_HOST = $protocolo + 'app.clear.ml'
   $env:CLEARML_FILES_HOST = $protocolo + 'files.clear.ml'
   Remove-Variable protocolo
   ```

3. Para validar que o código saiu do local:

   ```powershell
   uv run python -c "from quilha.mlops import configurar_tracking, credenciais_presentes; print(credenciais_presentes()); print(configurar_tracking())"
   ```

   Esperado: `True` e `('clearml', False)`. Sem credenciais, o resultado é `False` e
   `('sqlite:///...', True)`.

4. Rode os notebooks da fase no terminal com as variáveis definidas:

   ```powershell
   uv run jupytext --to notebook --execute notebooks/clean/04_modelagem.py -o notebooks/executed/04_modelagem.ipynb
   uv run jupytext --to notebook --execute notebooks/clean/05_avaliacao.py   -o notebooks/executed/05_avaliacao.ipynb
   uv run jupytext --to notebook --execute notebooks/clean/06_consolidado.py -o 06_consolidado.ipynb
   ```

   Ao fechar o terminal, as variáveis da sessão deixam de existir.

---

## Erros comuns

| Sintoma | Causa provável | Ação |
|---|---|---|
| Workflow falha com `Segredos CLEARML_API_* ausentes` | Segredos não cadastrados no repositório | Settings → Secrets and variables → Actions |
| `credenciais_presentes()` devolve `False` (local) | Variáveis não definidas nesta sessão | Definir as variáveis no terminal do Quilha |
| Aviso "Credenciais do ClearML ausentes" no treino | Faltou uma das duas variáveis | Conferir nome e valor das duas |
| Aviso "ClearML indisponível (...)" | Host ausente/incorreto, pacote `clearml` ausente ou rede bloqueada | Conferir os três hosts, o pacote (`uv sync --all-groups`) e a configuração do ClearML |
| `401`/`403` ao logar | Credenciais incorretas ou revogadas | Gerar novamente em Settings → Workspace → API Credentials |
| Tracking cai no SQLite apesar de credenciais | ClearML não subiu (fail-open) | Ver o aviso emitido no console e conferir credenciais/pacote |

---

## Regra de segurança

- **Credenciais somente em GitHub Secrets** (caminho de nuvem) ou em variáveis de ambiente
  **da sessão do terminal** (caminho local). Nunca no escopo persistente `User`/`Machine`,
  em código ou no repositório.
- Feche o terminal do projeto ao terminar para remover as variáveis da sessão.
- O `mlflow.db`, o `mlartifacts/` e o `clearml.conf` já estão no `.gitignore`.
- Rotacione as chaves de API periodicamente (Settings → Workspace → API Credentials).

---

## Estado sem credencial (garantia de portabilidade)

Sem as duas variáveis (ou sem o pacote `clearml`), `contexto_run` aponta para o MLflow
local em `sqlite:///mlflow.db`; sem o pacote `mlflow`, devolve um `Registro` inativo em
que todos os métodos de logging viram *no-op* e o treino segue até o fim. É o que
permite o notebook consolidado rodar sem token nenhum.
