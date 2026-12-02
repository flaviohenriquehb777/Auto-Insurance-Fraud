# Fase 6 — Implantação (CRISP-DM) · Parecer

**Configuração final travada (Parte 0):** o modelo implantado é o `Pipeline` serializado em
[models/pipeline_fraude.joblib](../models/pipeline_fraude.joblib) — **SHA-256
`65c7eb5ea1325f4911f9223fa3bf1d2f7aec909e77a30865a47f25a837bb10a3`** — cujo estimador final é
**XGBoost** (`max_depth=4`, `n_estimators=350`, `learning_rate=0.03`, `subsample=0.85`,
`colsample_bytree=0.7`, `gamma=3`, `min_child_weight=5`, `reg_lambda=1`, `scale_pos_weight=1`,
`random_state=42`), alimentado pelas **18 features canônicas** de `quilha.preparacao.FEATURES`.
Essa configuração **não muda** nesta fase, porque o negócio confirmou que **todas as preditoras
são conhecidas e definitivas no momento da abertura** — não há vazamento temporal (Ramo A).

***

## Parte 0 — Reconciliação e decisão pendente · CONCLUÍDA

### A resposta do gerente de sinistros (registro literal)

> A base `quilha_sinistros.csv` é consolidada e representa a **fotografia exata do sinistro no
> momento da sua abertura** (exceto os campos que claramente envolvem o resultado no fechamento
> do sinistro). Para a construção do modelo preditivo, importa estritamente o que a seguradora
> sabe nesse instante inicial. Alterações que ocorram mais tarde na vida real (como a entrega
> posterior de um documento) não devem ser consideradas na modelagem para evitar o vazamento de
> dados.
>
> - **Dias de apólice:** dado definitivo e matemático — tempo decorrido do início da apólice até
>   a data de abertura.
> - **Terceiro identificado:** registra a declaração feita **no ato do aviso** — Sim, Não ou Não
>   se aplica.
> - **Boletim de ocorrência:** indica a situação do documento **na abertura** — Sim, Não ou em
>   branco (o branco cabe à equipe decidir; ver decisão já tomada abaixo).

### Veredito: **Ramo A — premissa temporal confirmada**

As três preditoras em dúvida são **conhecidas e definitivas no momento da triagem**. Logo:

| Preditora | Situação na abertura | Vazamento | Decisão |
|---|---|---|---|
| `dias_de_apolice` | definitivo e matemático | **Não** | mantida |
| `terceiro_identificado` | declaração no ato do aviso | **Não** | mantida |
| `boletim_ocorrencia` | situação do documento na abertura | **Não** | mantida |

**Ressalva R1 da auditoria da Fase 5: encerrada.** No Ramo A **não há re-treino** e **não é
preciso medir** o custo de remover qualquer dessas preditoras (a medição só existiria no
Ramo B).

**Sobre o `boletim_ocorrencia` em branco** (ponto que o negócio devolveu para nós): a decisão já
está tomada desde a Fase 2 e permanece — o branco vira a **categoria própria "Não informado"** e
**nunca é imputado**. O branco carrega sinal; imputá-lo o apagaria.

### Reauditoria do artefato (saída real, nada digitado à mão)

| Verificação | Resultado |
|---|---|
| SHA-256 do `.joblib` | `65c7eb5ea1325f4911f9223fa3bf1d2f7aec909e77a30865a47f25a837bb10a3` — confere com o auditado |
| Tamanho do arquivo | 449.791 bytes |
| Etapas do Pipeline | `preparo` → `imputacao` → `modelo` |
| Estimador final | `xgboost.sklearn.XGBClassifier` |
| Hiperparâmetros | `max_depth=4`, `n_estimators=350`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.7`, `gamma=3`, `min_child_weight=5`, `reg_lambda=1`, `scale_pos_weight=1`, `random_state=42` |
| Features no artefato | **18**, na ordem canônica (idêntica a `FEATURES`) |
| Teste de fumaça — Campeão @900 (ago/2026) | `TP=201` · `FP=699` · `FN=80` · precisão 22,33% · cobertura 71,53% · **R$ 3.731.700,00** |
| Cross-check — Regra atual (> R$ 50 mil) @900 | 927 acima do limiar, 900 periciados · `TP=14` · **−R$ 326.200,00** |
| Ganho da política sobre a regra atual | **R$ 4.057.900,00** |

O teste de fumaça **reproduz exatamente** o número auditado na Fase 5. A configuração está
travada.

### Consequências para o restante da fase

1. **Sem re-treino** — o artefato auditado é o artefato implantado.
2. **A Parte 1 (blindagem da fronteira) está liberada** para começar.
3. O app (Parte 2) e o notebook consolidado (Parte 3) partem deste mesmo hash.

***

## Parte 1 — Blindagem da fronteira (camadas 2 e 3 da vírgula) · CONCLUÍDA

A porta única de entrada sempre foi `pipeline.predict`; o que faltava era **fechar a porta a dado
inválido em vez de prever errado**. Duas camadas novas, ambas comentadas em português:

| Camada | Onde vive | O que faz |
|---|---|---|
| 2 — contrato na fronteira | [src/quilha/contrato.py](../src/quilha/contrato.py) | Valida os **14 campos de abertura**; se um número não converte, **recusa com erro explícito** e diz qual linha do lote falhou. **Nunca imputa na fronteira.** |
| 3 — alarme no silêncio | [src/quilha/monitoramento.py](../src/quilha/monitoramento.py) | Mede a **fração imputada por feature** a cada lote; acima de **5%** dispara alerta de *"problema de dado, não de fraude"*. |

### Bateria adversarial (saída real, nada digitado à mão)

| Entra em `valor_reclamado` | `_numero` devolve | Veredito do contrato |
|---|---|---|
| `'8837,07'` | 8837.07 | **ACEITO** |
| `'8837.07'` | 8837.07 | **ACEITO** |
| `'21.700,00'` | `<NA>` | **RECUSADO** — não converte (formatos aceitos: `'8837,07'` ou `'8837.07'`) |
| `'R$ 100,00'` | `<NA>` | **RECUSADO** — não converte |
| `'1.234'` | 1.234 | **ACEITO** (risco de 1.000× documentado) |
| `''` / `None` | `<NA>` | **RECUSADO** — vazio: o contrato não imputa |

Outros campos: `data_abertura='13:53'` e `'18/07/2026'` → **recusados** (só ISO `AAAA-MM-DD`);
`hora_ocorrencia='99:99'` → **recusado**; `uf='XX'`, `tipo_sinistro='Batida'`,
`canal_abertura=''` → **recusados**; `boletim_ocorrencia=''` → **ACEITO** (branco é caso de
negócio e vira "Não informado"); coluna ausente → erro `'(ausente)'` com o nome do campo.

### Monitor de imputação (camada 3)

| Cenário | Resultado real |
|---|---|
| Mês de teste real (11.904 sinistros) | **0 imputações** em todas as features — alertas `[]` |
| Lote com `valor_reclamado` em branco (100 sinistros) | **3 features** sinalizadas a **100%** (`valor_reclamado`, `razao_reclamado_fipe`, `faixa_valor_reclamado`) |

Um único branco em `valor_reclamado` contamina as **três features** que dependem dele — por isso o
monitor denuncia o campo de origem, não só a coluna derivada.

### Achado real que mudou o desenho

`pd.to_datetime("13:53", format="mixed")` **não** devolve `NaT`: resolve para **hoje às 13:53**; e
`"03/04/2026"` seria lido como **4 de março**. Era uma **falha silenciosa de verdade** (data virava
o dia da execução). Correção: o contrato aceita **apenas** data ISO explícita `AAAA-MM-DD` ou um
objeto `datetime.date`/`Timestamp`.

### Critério de saída — atendido

| Critério do prompt | Resultado |
|---|---|
| `'21.700,00'` ou `'R$ 100,00'` recusado com erro explícito | **atendido** (linha a linha, acima) |
| `'8837,07'` aceito e prevê corretamente | **atendido** (payload de 14 colunas prevê igual à linha crua completa) |
| Teste que trava o contrato no CI | **atendido** — [tests/test_contrato.py](../tests/test_contrato.py), **49 testes** |
| Monitor imprime a fração por feature | **atendido** (tabela acima) |

Verificação de qualidade: `ruff check src tests` → **All checks passed!**; `pytest -q` →
**106 passed in 25.60s**.

***

## Parte 2 — O app de triagem (Streamlit) · CONCLUÍDA

O app **não decide fraude**: ele **prioriza** a fila, **explica** por que um sinistro subiu e
**mostra o valor** da política. A decisão de periciar é humana — a mensagem permanente de todas
as telas é *"O modelo ordena, a política decide, o perito confirma."*

| Arquivo | Papel |
|---|---|
| [src/quilha/app.py](../src/quilha/app.py) | Toda a lógica como **função pura** (testável sem UI) + as três telas em `main()`. O `streamlit` só é importado dentro de `main()`. |
| [app.py](../app.py) | Lançador da raiz (`streamlit run app.py`): põe `src/` no caminho de importação, sem regra de negócio. |
| [tests/test_app.py](../tests/test_app.py) | **20 testes** de nível de função — porta, fila, linguagem e número. |

### As três telas

1. **Fila do mês** — recebe o lote, passa pelo contrato (camada 2), pontua, ordena por escore e
   corta em `k`; exporta a fila em CSV.
2. **Sinistro individual** — escore, posição na fila, faixa de prioridade e os sinais SHAP em
   linguagem de priorização.
3. **Valor e governança** — o ganho em reais com IC, o valor por sinistro, a saúde do modelo
   (hash + imputações) e os gatilhos de circuit breaker.

### Decisões de implantação travadas (levadas ao resumo da diretoria)

| # | Decisão | Razão de mundo real |
|---|---|---|
| **D1** | Lote com linha inválida **recusa o lote inteiro** (*fail closed*) | A fila é uma ordenação sobre o **universo fechado do mês**: omitir linhas em silêncio pode omitir a fraude. O app devolve a **lista de erros por linha** (campo, valor, motivo) em CSV para correção rápida. |
| **D2** | Semáforo **por posição, nunca por culpa** | 🔴 = dentro da capacidade (`posição ≤ k`); 🟡 = até `2 × k` (capacidade do mês seguinte); 🟢 = o resto. É posição em fila de trabalho, não veredito sobre a pessoa. |
| **D3** | Valor por sinistro como **faixa**, com a **taxa observada** ao lado | A probabilidade do campeão **não é calibrada** (Brier 0,014702 sem calibração vs 0,014688 com isotonic — ganho de 0,000011; sigmoid piora para 0,015210). O número aparece como estimativa, ancorado na taxa observada da faixa de escore. |
| **D4** | Capacidade **proporcional ao lote**: `k = 900 × n / 12.024` | Mantém a **taxa de perícia** (900/12.024 = 7,485%) constante. É o que preserva a economia auditada: periciar mais fundo na fila derruba a precisão abaixo dos 22,33% medidos. |

### Evidência real (saída do `pytest` e do smoke test, nada digitado à mão)

| Verificação | Resultado real |
|---|---|
| `ruff check src tests` | **All checks passed!** |
| `pytest tests/test_app.py -q` | **20 passed in 3.45s** |
| `pytest -q` (suíte completa) | **126 passed in 17.87s** |
| Fila do mês de teste (11.904 sinistros) | ordenada pelo escore; corte em `k = 891`; topo = `SIN-26-100637` (escore 0,956084); **201 fraudes** nas primeiras posições (**22,56%** de acerto) |
| Sinistro individual (topo) | escore 0,956084 · valor bruto R$ 20.047,02 · faixa 0,1802 com **taxa observada 17,88%** → R$ 3.180,86 · piso 3,2258% |
| A porta (lote com `valor_reclamado='21.700,00'` e `uf='ZZ'`) | **42 erros** de contrato listados por linha/campo/valor; **nenhuma** predição emitida |
| Conferência do artefato | `TP=201`, `periciados=900`, **R$ 3.731.700,00**, `confere=True` |
| Hash do `.joblib` implantado | `65c7eb5e…bb10a3` |
| Saúde e drift | 0 imputações e `alertas=[]` no mês de teste; PSI ≤ 0,0079 em todas as features (**estável**) |

### Um ponto de atenção honesto: 891 × 900

A tela de fila aplica **D4** e corta o lote de agosto (11.904 sinistros, ~1% abaixo do mês de
referência de 12.024) em **891 perícias**; a **conferência do artefato** usa `k = 900`, que é a
capacidade cheia com que a Fase 5 mediu o `Resultado@900`. Os dois números **não se contradizem**:
o primeiro é a fila **operacional** proporcional ao lote; o segundo é a **reprodução do número
auditado**. O topo da fila é idêntico nos dois casos (as 201 fraudes estão nas primeiras
posições), então o acerto não muda — só as 9 últimas perícias do corte. A decisão de manter a
proporcionalidade é deliberada: é ela que conserva a **taxa** de perícia e, com ela, a economia
auditada.

### Critério de saída — atendido

| Critério do prompt | Resultado |
|---|---|
| O app sobe local e prioriza uma fila de exemplo | **atendido** (fila do mês de teste acima) |
| Mostra escore + SHAP + faixa para um sinistro individual | **atendido** (escore, posição, faixa e sinais SHAP) |
| Exibe o painel de valor com os números reais | **atendido** (R$ 3.731.700 × −R$ 326.200, IC e conferência `confere=True`) |
| **Sem** afirmar fraude em nenhum ponto | **atendido** — teste `test_rotulos_e_mensagem_permanente_nao_acusam_ninguem` |

***

## Parte 3 — O notebook consolidado único · CONCLUÍDA

O entregável de maior peso é **um único notebook que conta o case inteiro**, das Fases 1 a 6,
sem infraestrutura nem credencial: ele **roda de ponta a ponta e imprime os números** que a
diretoria cobra. Não é um relatório — é a **prova reprodutível** do resultado.

| Arquivo | Papel |
|---|---|
| [notebooks/clean/06_consolidado.py](../notebooks/clean/06_consolidado.py) | Fonte Jupytext (percent). É a peça versionada e revisável no Git. |
| `06_consolidado.ipynb` (raiz) | Notebook **executado**, entregável local (ignorado pelo Git via `/*.ipynb`). |

```bash
uv run jupytext --to notebook --execute notebooks/clean/06_consolidado.py -o 06_consolidado.ipynb
```

### As sete seções (0 a 7), no rastro das cinco perguntas do comitê

0. **Setup** — raiz tolerante ao caminho, `SEED=42`, versões e cronômetro.
1. **Negócio** — parâmetros do case, piso `p*` e a pergunta que encerra tudo.
2. **Dados e colunas** (Pergunta 1) — leitura crua e a **ablação de idade/UF** com o mesmo protocolo.
3. **Análise descritiva** (Pergunta 2) — taxas por tipo, canal, boletim, tempo de apólice e valor reclamado, calculadas da base crua.
4. **Modelagem** (Pergunta 3) — seis modelos, o campeão e o confronto treino (CV) × teste (holdout).
5. **Avaliação** (Perguntas 4 e 5) — política, economia, curva `Resultado(k)`, sensibilidade, bootstrap, backtest e disparidade.
6. **Implantação** (Fase 6) — identidade do artefato, contrato na fronteira, app, governança, SHAP e MLOps.
7. **Quadro de Respostas** — os **24 campos**, medidos e impressos, e o tempo real.

### Evidência real (inspeção do `.ipynb` executado, nada digitado à mão)

| Verificação | Resultado real |
|---|---|
| Células | **30** (22 código + 8 markdown) |
| Células com erro | **0** |
| Campos do Quadro impressos | **24 de 24** |
| Tempo real de execução | **79,20 s** |
| Contrato na fronteira (payload inválido) | `1 erro` listado → `pontuar_lote RECUSOU o lote inteiro (fail closed)` |
| Conferência do valor da política | `TP=201`, `periciados=900`, precisão 22,33%, **R$ 3.731.700,00**, `confere=True` |
| Hash do `.joblib` | `65c7eb5e…bb10a3` |
| MLOps remoto | Tasks das Fases 4/5 criadas e campeão publicado como `OutputModel`; uploads de arquivos temporários aguardaram correção síncrona |

### Divergências honestas — três números que não "fecham" ao pé da letra

Registradas dentro do próprio notebook, porque **procedência distinta não é erro**:

1. **Capacidade do lote: `891 × 900`.** A regra **D4** aplica `round(900 × 11.904 / 12.024) = 891`
   (proporcional ao lote de agosto); o corte auditado fixa a **capacidade mensal cheia** de 900.
   Já explicado na Parte 2 — não se contradizem.
2. **Regra atual: `927 × ~950`.** `regra_atual_do_case` gera **927** pedidos acima do limiar de
   R$ 50 mil; o texto do case fala em "~950" — arredondamento da narrativa.
3. **Métricas de treino: CV × recomputação.** O notebook usa a **média da CV de 5 folds**
   (ROC 0.940794 · PR 0.519659), não o resultado direto no treino ajustado. Ambas são válidas;
   a **procedência** é que muda.

### Critério de saída — atendido

| Critério do prompt | Resultado |
|---|---|
| Roda de ponta a ponta **sem credencial** | **atendido** — o MLOps degrada para `sqlite:///mlflow.db`; o `try/except` prova a degradação |
| Imprime os **24 números** do Quadro | **atendido** — 24/24 campos impressos |
| Mede e registra o **tempo real** | **atendido** — **79,20 s** |
| Contrato recusa dado inválido (saída real) | **atendido** — `RECUSOU o lote inteiro (fail closed)` |

***

## Parte 4 — O resumo executivo (`.docx`) · CONCLUÍDA

O segundo entregável do case é um resumo executivo de **1–2 páginas** em **DOCX**, dividido nas
**cinco perguntas do comitê** e fechado pelo **Quadro de Respostas** (24 campos, fora do limite de
2 páginas). Ele não recria número nenhum: é montado a partir da **mesma fonte única** que o
notebook usa — o CSV `reports/tabelas/avaliacao_quadro_respostas.csv` —, de modo que `.docx` e
`.ipynb` **não podem divergir por construção**.

| Arquivo | Papel |
|---|---|
| [src/quilha/relatorio.py](../src/quilha/relatorio.py) | Gerador do `.docx` a partir do CSV (fonte única). |
| [tests/test_relatorio.py](../tests/test_relatorio.py) | 6 testes: leitura do CSV, agrupamento em 5 partes e estrutura do documento. |
| `Relatorio_Quilha_Fraude.docx` (raiz) | **Entregável** gerado (ignorado pelo Git via `/*.docx`). |

```bash
# O pacote vive em src/ (não instalado como pacote): PYTHONPATH resolve o import.
$env:PYTHONPATH="src"; uv run python -m quilha.relatorio
# -> Relatório gerado: Relatorio_Quilha_Fraude.docx
```

### As cinco partes + o Quadro (cada uma com o número medido)

| Parte | Pergunta do comitê | Número que sustenta |
|---|---|---|
| P1 | Quais variáveis entram no modelo | **18 features**; colunas fora e idade/UF **com** e **sem** (ROC/PR) |
| P2 | O que a base revela sobre o risco | Taxas por grupo; faixa **40–50 mil a 25,15%** |
| P3 | Qual modelo e como ele performa | Modelos comparados; **XGBoost**; ROC/PR de treino e teste |
| P4 | Qual política adotar e quanto rende | **201 fraudes**, **R$ 3.731.700** × **−R$ 326.200**, ganho **R$ 4.057.900** |
| P5 | Quantas perícias manter e até onde vale | Acerto mínimo **3,23%**, **k=1.430**, **235 fraudes a 1.800** |

### Regra de ouro — conferência campo a campo

Cada uma das 24 respostas do CSV foi procurada, uma por uma, no `.ipynb` executado **e** no
`.docx`. Saída real do script de conferência:

```
linhas do CSV                : 24
partes no .docx              : 5
tabelas no .docx             : 1 (linhas: [25])
respostas AUSENTES no .ipynb : 0 []
respostas AUSENTES no .docx  : 0 []
OK
```

A conferência **pegou uma divergência real** antes de fechar: 3 respostas existiam no CSV (escrito
pela Fase 5) mas eram **recomputadas com texto diferente** pelo notebook 06 — duas usavam **ponto**
decimal (`.6f`) onde o CSV usa **vírgula**, e uma omitia a frase *"0,9% do desvio do bootstrap"*.
Corrigi o 06 para **reproduzir o artefato auditado** (helper `fracao_pt` + duas frases alinhadas) e
reexecutei o notebook: **0 erros**, as 24 linhas, agora com fidelidade total. É por isso que a
conferência aponta **0 ausentes nos dois lados** — o `.docx` não "conserta" o `.ipynb`: os dois
passam a dizer exatamente o mesmo.

### Critério de saída — atendido

| Critério do prompt | Resultado |
|---|---|
| `.docx` com as **5 partes + Quadro** | **atendido** — 5 partes + tabela de **25 linhas** (cabeçalho + 24) |
| Números conferidos contra as saídas do `.ipynb` | **atendido** — `0` respostas ausentes no `.ipynb` e no `.docx` |
| `python-docx` no `pyproject.toml` | **atendido** — grupo `dev`, `python-docx==1.2.0` (+ `lxml==6.1.3`) |
| Suíte verde com os testes novos | **atendido** — `ruff check src tests` → *All checks passed!*; `pytest -q` → **132 passed** |

***

## Parte 5 — Verificação final e encerramento documental · CONCLUÍDA

A execução autenticada criou a Task `e593436c4acf43d58903777de0aadaf0`, mas a métrica da Fase 6
não foi enviada: uma variável de resultado foi sobrescrita pelo loop de SHAP antes da chamada de
logging. A causa foi corrigida em `notebooks/clean/06_consolidado.py`. Também foi corrigida a
remoção prematura de arquivos temporários antes do fim dos uploads ClearML; a próxima execução
autenticada confirmará ambas as correções. O smoke test separado já confirmou o envio de uma métrica
e um artefato.

```text
Smoke test: Task 037ddf480c7040ed854b49110d1bfbdf
Métrica: smoke_test = 1
Artefato: smoke_test_artifact
```

### Evidências finais

| Verificação | Resultado observado |
|---|---|
| `uv run ruff check src tests` | `All checks passed!` |
| `uv run pytest -q` | **172 passed in 17.07s** |
| Notebook consolidado executado | **30 células** (22 código), **0 erros**, **24/24** respostas conferidas; **58,47 s** |
| Tracking remoto | 2 Tasks na Fase 4, 2 na Fase 5 e Task criada no consolidado; campeão publicado como `OutputModel`; métricas/artefatos temporários aguardando reexecução |
| Fallback do MLOps | Rota sem credenciais coberta por teste; usa SQLite local (`mlflow.db`) |
| Conferência CSV → `.ipynb` → `.docx` | **24** respostas, 5 partes, tabela com 25 linhas, **0 ausentes** em ambos |
| Smoke test visual local | App abriu na fila de demonstração e na tela de valor; interface exibiu moeda em pt-BR |
| Favicon | Servido pelo Streamlit a partir de `assets/brand/favicon.png` |
| README | Estrutura, métricas, instruções, limitações e hospedagem documentadas |

O notebook apresentou a resposta final medida: política de 900 perícias com **R$ 3.731.700,00**
contra **−R$ 326.200,00** da regra atual, ganho de **R$ 4.057.900,00** e IC 95% bootstrap de
**R$ 3.537.100,00 a R$ 4.665.500,00**. A imagem no README é uma captura real da tela local de
valor e governança, com os separadores monetários corrigidos para pt-BR.

### Frase de encerramento do projeto

> Foi entregue um Pipeline XGBoost auditado, um contrato que recusa lotes inválidos, uma interface
> que prioriza sem acusar, monitoramento e dois entregáveis reproduzíveis. No holdout de agosto de
> 2026, o corte de 900 perícias gerou **R$ 3.731.700,00** líquidos, **R$ 4.057.900,00** acima da
> regra vigente. A recomendação precisa ser reavaliada se o resultado realizado ficar abaixo de
> zero ou se a Precisão@900 cair abaixo do piso de equilíbrio de **3,2258% por dois meses seguidos**;
> os valores são evidência do estudo de caso, não garantia de desempenho futuro.

### Limite do encerramento

A documentação e as verificações locais estão concluídas, e **o app foi publicado e
validado** no Streamlit Community Cloud. O aceite visual (UAT) foi realizado em
13/11/2026 — veja registro abaixo. Os merges dos PRs #2 e #3 na `main` foram concluídos; a
configuração do GitHub Pages segue como etapa final pendente.

Consulta aos PRs (13/11/2026) — registro histórico: o [PR #2](https://github.com/flaviohenriquehb777/Auto-Insurance-Fraud/pull/2)
(`feature/fase-5-avaliacao` → `main`) e o [PR #3](https://github.com/flaviohenriquehb777/Auto-Insurance-Fraud/pull/3)
(`feature/fase-6-implantacao` → `feature/fase-5-avaliacao`) estavam abertos e mergeáveis, na ordem
profissional de integração (Fase 5 primeiro). Ambos foram posteriormente mergeados na `main`.

### Publicação no Streamlit Community Cloud · CONCLUÍDA (13/11/2026)

O app foi publicado e validado no Streamlit Community Cloud, inicialmente a partir da branch
`feature/fase-6-implantacao` (conforme combinado: publicar antes do aceite visual final). Após o
merge dos PRs #2 e #3 na `main`, o deploy passou a ser servido da `main` — branch que recebe todo o
trabalho subsequente.

**Configuração do deploy:**

| Item | Valor |
|---|---|
| Repositório | `flaviohenriquehb777/Auto-Insurance-Fraud` |
| Branch | `main` (após merge dos PRs #2 e #3) |
| Entrypoint | `app.py` |
| Python | 3.12 |
| Secrets | vazio (o app não usa credenciais) |
| URL pública | **https://quilha-triagem.streamlit.app/** |

O Cloud detectou o `uv.lock` (prioridade máxima sobre `pyproject.toml`) e instalou as ~188
dependências via `uv sync`. O `app.py` na raiz injeta `src/` no `sys.path`, então o pacote
`quilha` é importável sem `PYTHONPATH`. Nenhum `requirements.txt` foi necessário.

**Smoke test no ambiente publicado (evidência real):**

| Tela | Verificação |
|---|---|
| Fila do mês | 11.904 sinistros de ago/2026 carregados; `k=891` (900 × 11.904 / 12.024); 201 fraudes nas 891 primeiras posições (22,56%); tabela e exportação CSV funcionam |
| Valor e governança | Política **R$ 3.731.700**, regra atual **R$ −326.200**, ganho **R$ 4.057.900**, IC 95% **[R$ 3.537.100; R$ 4.665.500]** — todos os valores em pt-BR e idênticos aos auditados |
| Sinistro individual | SHAP calculado e gráfico de contribuições renderizado; valor esperado R$ −273,87; o `import shap` dinâmico funciona no Cloud |

O favicon (`assets/brand/favicon.png`) e os assets estão versionados e servidos corretamente.

### Aceite visual (UAT) · CONCLUÍDO (13/11/2026)

O usuário realizou o UAT no ambiente publicado, exercitando os cinco cenários abaixo.
Todos passaram conforme esperado.

| # | Cenário | Arquivo | Resultado |
|---|---|---|---|
| 1 | Fila do mês com o mês de teste | (demonstração automática, holdout ago/2026) | ✅ 11.904 sinistros, `k=891`, 201 fraudes nas 891 primeiras posições (22,56%) |
| 2 | Valor e governança | — | ✅ Política R$ 3.731.700, regra atual −R$ 326.200, ganho R$ 4.057.900, IC 95% [R$ 3.537.100; R$ 4.665.500] |
| 3 | Sinistro individual — explicação SHAP | — | ✅ Gráfico de contribuições renderizado; valor esperado em pt-BR |
| 4 | Upload com erros (fail closed) | `lote_teste_uat.csv` (44 linhas, 4 inválidas) | ✅ Lote recusado; 4 erros exibidos com linha, campo, valor e motivo |
| 5 | Upload válido (caminho feliz) | `lote_teste_uat_valido.csv` (40 linhas) | ✅ Pontuação e ordenação; `k=3` (proporcional); fila exportável em CSV |

Os arquivos de teste sintéticos (`data/raw/lote_teste_uat.csv` e
`data/raw/lote_teste_uat_valido.csv`) foram gerados localmente com `random.seed(42)` e
**não** são versionados (ficam em `data/raw/`, cujo conteúdo é ignorado pelo Git).

***

## Progresso

| Parte | Descrição | Status |
|---|---|---|
| 0 | Reconciliação e decisão pendente | **concluída** — Ramo A |
| 1 | Blindagem da fronteira (camadas 2 e 3 da vírgula) | **concluída** — contrato + monitor, 49 testes |
| 2 | O app de triagem (Streamlit) | **concluída** — 3 telas, 20 testes, 126 na suíte |
| 3 | O notebook consolidado único | **concluída** — 30 células, 0 erros, 24/24 campos, 58,47 s |
| 4 | O resumo executivo `.docx` | **concluída** — 5 partes + Quadro, `0` ausentes nos dois lados, 6 testes |
| 5 | Verificação final e encerramento | **concluída documentalmente** — Ruff verde, 172 testes, entregáveis conferidos; app publicado em https://quilha-triagem.streamlit.app/; UAT concluído (5 cenários OK) |
