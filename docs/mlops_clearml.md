# Runbook — ClearML (tracking de experimentos)

**Projeto:** Detecção de fraude em sinistros de automóvel — Quilha Seguros
**Objetivo:** enviar as runs da fase (experimento `quilha-fraude-fase4`) para o ClearML,
mantendo a degradação limpa — sem credencial, o treino continua rodando no MLflow local
(SQLite em `mlflow.db`).

---

## Antes de tudo: quem faz o quê

ClearML, GitHub Secrets e GitHub Actions são ferramentas diferentes, com trabalhos
diferentes. Confundir as três é o erro mais comum:

| Ferramenta | Para que serve | Necessária para levar experimentos ao ClearML? |
|---|---|---|
| **ClearML** | Servidor de tracking na nuvem (Tasks, métricas, artefatos) | **Sim** — é o destino |
| **GitHub Secrets** | Guardar credenciais para o CI | **Não** — só se o treino rodar na nuvem |
| **GitHub Actions** | Rodar código automaticamente no push | **Não** — o treino roda local |

Não há passo nenhum no lado do GitHub: o ClearML autentica por credenciais de API,
não por GitHub App.

### Aviso técnico que muda o planejamento

O ClearML **não sincroniza runs entre servidores**. As runs já gravadas no `mlflow.db`
local (ou em qualquer outro backend) **não sobem sozinhas** para o ClearML. Levar
histórico existente exige **re-executar** o código com as credenciais do ClearML no
ambiente — a mesma regra que valia para qualquer backend de tracking.

---

## Como o código decide o destino

`quilha.mlops.configurar_tracking()` lê duas variáveis de ambiente. Com as **duas**
preenchidas, a run vira uma **Task remota** do ClearML e o MLflow local não é tocado;
sem elas, cai no SQLite local (`sqlite:///mlflow.db`).

- `CLEARML_API_ACCESS_KEY`
- `CLEARML_API_SECRET_KEY`

Para a hospedagem da ClearML, configure também os endereços dos serviços:

- `CLEARML_API_HOST=https://api.clear.ml`
- `CLEARML_WEB_HOST=https://app.clear.ml`
- `CLEARML_FILES_HOST=https://files.clear.ml`

As credenciais devem ser definidas **somente na sessão do terminal aberta dentro deste
projeto**. Não as grave no escopo `User` ou `Machine` do Windows: variáveis persistentes
são herdadas pelos outros projetos e podem enviar runs ao servidor/projeto errado. Os
valores nunca devem aparecer no código ou no Git.

O projeto de destino é fixado em `quilha.mlops.PROJETO_CLEARML`
(`Auto-Insurance-Fraud`), o mesmo workspace do ClearML.

---

## Passo a passo

### Parte 1 — ClearML (servidor e credenciais)

1. Acesse `app.clear.ml` (servidor ClearML) ou o servidor da sua organização.
2. Perfil → **Settings → Workspace → API Credentials** → **Create new credentials**
   (nome sugerido: `quilha-tracking`).
3. Copie **Access Key** e **Secret Key**. O valor não é reexibido — guarde no gerenciador
   de segredos, nunca em arquivo versionado.

### Parte 2 — Variáveis de ambiente (somente no terminal deste projeto)

4. Abra um PowerShell na raiz do repositório e defina as variáveis apenas para essa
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

5. Configure os hosts do ClearML hospedado na mesma sessão:

   ```powershell
   $protocolo = 'https://'
   $env:CLEARML_API_HOST = $protocolo + 'api.clear.ml'
   $env:CLEARML_WEB_HOST = $protocolo + 'app.clear.ml'
   $env:CLEARML_FILES_HOST = $protocolo + 'files.clear.ml'
   Remove-Variable protocolo
   ```

6. Execute os comandos de treino somente nesse terminal. Ao fechá-lo, as variáveis da
   sessão deixam de existir. Para trocar de projeto, abra outro terminal.

### Parte 3 — Verificação

7. Confirme que o código saiu do local e aponta para o ClearML:

   ```powershell
   $env:PYTHONPATH = 'src'; uv run python -c "from quilha.mlops import configurar_tracking, credenciais_presentes; print(credenciais_presentes()); print(configurar_tracking())"
   ```

   Esperado: `True` e `('clearml', False)`. Sem credenciais, o resultado é `False` e
   `('sqlite:///...', True)`.

8. Rode o notebook/treino e confirme a Task em `app.clear.ml`, no projeto
   `Auto-Insurance-Fraud` — parâmetros, métricas e artefatos ficam anexados à Task, e o
   Pipeline campeão aparece como `OutputModel`.

### Parte 4 — GitHub (somente se um dia treinarmos na nuvem)

9. **Não é necessário agora.** GitHub Secrets + Actions só entram se o treino for
   executado automaticamente no push. Como o treino precisa da base (6,57 MB) e leva
   ~30 min, isso é caro e desnecessário — o `ci.yml` do projeto faz lint + testes, que
   é o escopo correto de CI. Se um dia for preciso:
   `Settings → Secrets and variables → Actions → New repository secret`, com os dois
   nomes acima.

---

## Erros comuns

| Sintoma | Causa provável | Ação |
|---|---|---|
| `credenciais_presentes()` devolve `False` | Variáveis não definidas nesta sessão | Definir as variáveis no terminal do Quilha |
| Aviso "Credenciais do ClearML ausentes" no treino | Faltou uma das duas variáveis | Conferir nome e valor das duas |
| Aviso "ClearML indisponível (...)" | Host ausente/incorreto, pacote `clearml` ausente ou rede bloqueada | Conferir os três hosts, o pacote (`uv sync --all-groups`) e a configuração do ClearML |
| `401`/`403` ao logar | Credenciais incorretas ou revogadas | Gerar novamente em Settings → Workspace → API Credentials |
| Tracking cai no SQLite apesar de credenciais | ClearML não subiu (fail-open) | Ver o aviso emitido no console e conferir credenciais/pacote |

---

## Regra de segurança

- Credenciais somente em variáveis de ambiente **da sessão do projeto**; nunca no escopo
  persistente `User`/`Machine`, em código ou no repositório.
- Feche o terminal do projeto ao terminar para remover as variáveis da sessão.
- O `mlflow.db`, o `mlartifacts/` e o `clearml.conf` já estão no `.gitignore`.
- Rotacione as chaves de API periodicamente (Settings → Workspace → API Credentials).

---

## Estado sem credencial (garantia de portabilidade)

Sem as duas variáveis (ou sem o pacote `clearml`), `contexto_run` aponta para o MLflow
local em `sqlite:///mlflow.db`; sem o pacote `mlflow`, devolve um `Registro` inativo em
que todos os métodos de logging viram *no-op* e o treino segue até o fim. É o que
permite o notebook consolidado rodar sem token nenhum.
