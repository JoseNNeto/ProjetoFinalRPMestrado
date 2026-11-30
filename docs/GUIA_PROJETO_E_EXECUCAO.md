# Guia Geral do Projeto — Funcionamento e Execução

Este documento explica **como o projeto funciona de ponta a ponta** (na versão atual da branch `feat-modelo-hibrido`) e traz o **passo a passo completo para executar e testar tudo corretamente**.

---

## 1. Visão Geral do Experimento

O projeto implementa um protocolo experimental reprodutível de **Classificação Supervisionada Tabular** comparando **6 modelos** (4 classificadores individuais + 2 arquiteturas híbridas) em **10 bases de dados** de domínios distintos:

- **Validação cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Total de execuções:** $10 \text{ bases} \times 6 \text{ modelos} \times 5 \text{ folds} = \mathbf{300 \text{ treinamentos}}$
- **Métricas coletadas:** `f1_macro` *(métrica principal)*, `balanced_accuracy` e `fit_time` (segundos)
- **Validação estatística:** Teste não-paramétrico de **Friedman** seguido pelo pós-teste de **Nemenyi** ($\alpha = 0{,}05$) com **Diagrama de Diferença Crítica (CD Diagram)**

---

## 2. Como o Pipeline Funciona (Etapa por Etapa)

### Etapa 1 — Preparação e Saneamento das 10 Bases (`src/01_prepare_data.py`)

Lê os arquivos compactados em `dataset/*.csv.gz` (com prioridade para `data/raw/` caso existam lá), aplica limpeza específica para evitar *data leakage*, padroniza o nome da coluna alvo para `target` e salva as bases tratadas em `data/processed/*.csv.gz`, além de gerar a tabela de metadados em `results/dataset_metadata_dry_bean.csv`.

- **Subamostragem estratificada (`20.000` instâncias, `random_state=42`):** aplicada às 6 bases muito extensas para manter viabilidade computacional de modelos baseados em kernel (`SVC`), preservando a proporção original das classes.
- **Limpezas principais:**
  - **`01_card_transdata`** (Finanças / Fraude): alvo `fraud`, amostra estratificada de `20.000` (original: 1.000.000).
  - **`02_smoking_drinking`** (Saúde / Biometria): alvo `DRK_YN`, amostra estratificada de `20.000` (original: 991.346).
  - **`03_flight_delay`** (Aviação / Logística): filtra `ArrDel15` não nulo, mantém apenas atributos estritamente pré-voo (removendo data exata, IDs e qualquer coluna pós-voo), amostra estratificada de `20.000` (original: 563.737).
  - **`04_dry_bean`** (Agricultura / Morfologia): substituiu a antiga `EMG` (que possuía dependência temporal e repetição de sujeitos entre folds); remove 68 duplicatas exatas, restando `13.543` instâncias, 16 atributos numéricos e 7 classes (`Class`).
  - **`05_nasa_neo`** (Astrofísica / Órbita): remove `neo_id`, `name` e `orbiting_body` (constante), alvo `is_hazardous`, amostra estratificada de `20.000` (original: 338.199).
  - **`06_sdss_dr16`** (Astronomia): remove identificadores (`objid`, `run`, `rerun`, `camcol`, `field`, `plate`, `mjd`, `fiberid`), alvo `class` (3 classes), amostra estratificada de `20.000` (original: 70.000).
  - **`07_ai4i_2020`** (Indústria / Sensores): remove `UDI`, `Product ID` e os modos de falha (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) para evitar vazamento; alvo `Machine failure` (`10.000` instâncias).
  - **`08_electrical_grid`** (Energia / Sistemas): remove a coluna contínua `stab` (evita vazamento direto do alvo `stabf`; `10.000` instâncias).
  - **`09_steel_plates_faults`** (Indústria / Metalurgia): remove `id` e converte as 7 colunas *one-hot* mutuamente exclusivas de defeito em uma única coluna multiclasse `target` (`1.941` instâncias).
  - **`10_telco_churn`** (Negócios / Telecom): remove `customerID`, converte `TotalCharges` para numérico preservando `NaN` para imputação dentro do fold; alvo `Churn` (`7.043` instâncias).

---

### Etapa 2 — Pré-processamento Universal e Benchmark dos 6 Modelos (`src/02_run_benchmark.py` + `src/pso_adaptive_fusion.py`)

#### Prevenção estrita de *Data Leakage*
Em cada dobra externa (`StratifiedKFold(n_splits=5)`) e em cada dobra interna (`cv=3`) dos dois modelos híbridos, cada classificador/especialista possui seu próprio `Pipeline` contendo um clone independente do `ColumnTransformer`:
- **Numéricos:** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`
- **Categóricos:** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

Assim, medianas, médias, desvios padrão e categorias são aprendidos **exclusivamente** no conjunto de treino da dobra correspondente, nunca tocando no conjunto de validação/teste.

#### Os 6 Modelos Avaliados
1. **`SVM`:** `SVC(kernel="rbf", probability=True, random_state=42)`
2. **`KNN`:** `KNeighborsClassifier(n_neighbors=5, n_jobs=-1)`
3. **`Random Forest`:** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`
4. **`MLP`:** `MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=300, random_state=42)`
5. **`Hibrido (Stacking)`:** `StackingClassifier` combinando pipelines independentes de `SVM`, `Random Forest` e `KNN` (`cv=3`, `stack_method="predict_proba"`) com meta-classificador `MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=300)`.
6. **`Hibrido (PSO Adaptativo)` *(proposta principal)*:** implementado em `src/pso_adaptive_fusion.py` (`PSOAdaptiveFusionClassifier`):
   - **Treinamento:** gera probabilidades *out-of-fold* (`cv=3`) dos 3 especialistas (`SVM`, `Random Forest`, `KNN`); executa **PSO** (`24` partículas, `30` iterações, limites $a_i \in [-4, 4]$ e $b_i \in [0, 4]$) para aprender 6 coeficientes $\theta = (a_1, a_2, a_3, b_1, b_2, b_3)$ maximizando diretamente o **F1-Score Macro OOF** (com desempate pela menor média quadrática dos coeficientes); ao final, reajusta os 3 pipelines no treino externo completo.
   - **Inferência:** para cada nova amostra $x$, calcula a confiança de cada especialista via entropia normalizada:
     $$h_i(x) = \operatorname{clip}_{[0,1]}\left(1 + \frac{\sum_{c=1}^{C} p_{ic}(x)\log p_{ic}(x)}{\log C}\right)$$
     converte em pesos dinâmicos por amostra via *softmax* ($z_i(x) = a_i + b_i h_i(x)$) e combina as probabilidades por média ponderada antes do `argmax`.

As 300 execuções são gravadas incrementalmente em `results/metrics_raw_dry_bean.csv`.

---

### Etapa 3 — Análise Estatística (`src/03_stats_analysis.py`)

Lê `results/metrics_raw_dry_bean.csv`, valida rigorosamente se a grade completa de 300 registros (10 bases $\times$ 6 modelos $\times$ 5 folds) está intacta e gera em `results/stats_dry_bean/`:
- `summary_table.csv` — médias, desvios padrão e ranks numéricos por base e modelo.
- `summary_table_formatted.csv` — tabela pronta para slides (`Média ± DP (rank)` + linhas de `Rank Médio` e `Tempo Médio de Treino (s)`).
- `nemenyi_pvalues.csv` — matriz de $p$-valores par-a-par do pós-teste de Nemenyi.
- `stats_summary.txt` — relatório completo de Friedman + Nemenyi.
- `cd_diagram.png` — Diagrama de Diferença Crítica em alta resolução (`300 DPI`).

#### Resumo dos Resultados Oficiais Atuais (`results/stats_dry_bean/`)
- **Friedman:** $\chi^2_F = 15{,}0857$, $p = 0{,}0100$ (rejeita $H_0$ a $\alpha = 0{,}05$).
- **Diferença Crítica (Nemenyi):** $CD = 2{,}3842$.
- **Ranks Médios (`F1-Score Macro`, 1 = melhor):**
  1. **`Hibrido (PSO Adaptativo)`**: **2,20** *(melhor rank médio; diferença significativa a 5% frente ao `KNN`, $p = 0{,}03345$)*
  2. `MLP`: **2,80**
  3. `Random Forest`: **2,80**
  4. `Hibrido (Stacking)`: **4,10**
  5. `SVM`: **4,40**
  6. `KNN`: **4,70**

---

### Etapa 4 — Estudo de Ablação e Testes (`src/04_run_hybrid_ablation.py` e `tests/`)

- **Ablação (`src/04_run_hybrid_ablation.py`):** compara `uniform` (média simples), `pso_fixed` (pesos fixos por PSO), `pso_adaptive` (pesos dinâmicos por confiança) e `stacking` sob o mesmo paralelismo controlado (`threadpool_limits(limits=1)`). O piloto em `07_ai4i_2020` e `09_steel_plates_faults` está salvo em `results/hybrid_ablation_pilot.csv`.
- **Testes automatizados (`tests/`):** 17 testes unitários (`unittest`) que verificam matemática da fusão, isolamento de pré-processamento contra *data leakage*, reprodutibilidade da ablação, execução do benchmark e validação da grade estatística.

---

## 3. O que Você Precisa para Rodar o Projeto Direitinho

### Avisos Importantes Antes de Executar
1. **Os resultados oficiais já estão salvos no repositório** (`results/metrics_raw_dry_bean.csv` e `results/stats_dry_bean/`). Você não precisa rodar o benchmark completo novamente (que leva mais de 1 hora) apenas para consultar tabelas e gráficos.
2. **A pasta `data/processed/` é ignorada pelo Git:** ao clonar o projeto ou trocar de branch, é obrigatório rodar `python src/01_prepare_data.py` antes de rodar `02_run_benchmark.py` (para gerar as 10 bases tratadas, incluindo `04_dry_bean.csv.gz`).
3. **Proteção contra sobrescrita:** os scripts `02_run_benchmark.py`, `03_stats_analysis.py` e `04_run_hybrid_ablation.py` **não sobrescrevem** arquivos de saída já existentes. Para novos testes, passe um novo `--results-path` (ou use `--resume` no benchmark).

### Passo a Passo no PowerShell (Windows)

#### 1. Preparar / ativar o ambiente virtual (`.venv`)
Se a `.venv` já existir na raiz do projeto:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Se estiver em um computador novo (sem `.venv`):
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### 2. Validar o ambiente com a suíte de testes (~25 segundos)
```powershell
python -m unittest discover -s tests -v
```
Resultado esperado: `Ran 17 tests ... OK`.

#### 3. Gerar as 10 bases preparadas em `data/processed/` (~1 minuto)
```powershell
python src/01_prepare_data.py
```

#### 4. Teste rápido (*smoke test*) do Híbrido PSO (alguns segundos)
Executa apenas o PSO em 1 base com 2 folds, gravando em um CSV temporário sem alterar os resultados oficiais:
```powershell
python src/02_run_benchmark.py --datasets 07_ai4i_2020 --models pso --n-splits 2 --results-path results/pso_smoke.csv
```

#### 5. (Opcional) Reexecutar o benchmark completo (300 treinamentos)
```powershell
python src/02_run_benchmark.py --results-path results/metrics_raw_dry_bean_novo.csv
```
Se interromper no meio, retome exatamente de onde parou usando `--resume` com o mesmo caminho:
```powershell
python src/02_run_benchmark.py --resume --results-path results/metrics_raw_dry_bean_novo.csv
```

#### 6. (Opcional) Regerar a análise estatística e o Diagrama CD
Como o script preserva arquivos existentes, mova ou apague `results/stats_dry_bean/` antes e execute:
```powershell
python src/03_stats_analysis.py
```

#### 7. (Opcional) Rodar o estudo de ablação em um novo CSV
```powershell
python src/04_run_hybrid_ablation.py --datasets 07_ai4i_2020 09_steel_plates_faults --n-splits 2 --results-path results/ablation_teste.csv
```

---

## 4. Mapa Rápido do Repositório

```text
├── dataset/                              # 10 bases brutas compactadas (.csv.gz) versionadas no Git
├── data/
│   ├── raw/                              # Entrada opcional alternativa para bases brutas (ignorada no Git)
│   └── processed/                        # 10 bases limpas geradas por 01_prepare_data.py (ignoradas no Git)
├── src/
│   ├── 01_prepare_data.py                # Limpeza, subamostragem estratificada e metadados
│   ├── 02_run_benchmark.py               # Benchmark 5-Fold Stratified CV dos 6 modelos
│   ├── 03_stats_analysis.py              # Tabelas, Friedman, Nemenyi e cd_diagram.png
│   ├── 04_run_hybrid_ablation.py         # Estudo de ablação das estratégias de fusão
│   └── pso_adaptive_fusion.py            # Implementação do PSOAdaptiveFusionClassifier
├── tests/                                # 17 testes unitários (unittest)
├── results/
│   ├── dataset_metadata_dry_bean.csv     # Metadados oficiais das 10 bases (Slide 1)
│   ├── metrics_raw_dry_bean.csv          # 300 execuções oficiais por fold
│   ├── hybrid_ablation_pilot.csv         # Resultados do piloto de ablação
│   └── stats_dry_bean/                   # Tabelas finais, p-valores, stats_summary.txt e cd_diagram.png
├── docs/
│   ├── modelo hibrido.drawio             # Diagrama editável do Híbrido PSO (e .png / .svg)
│   ├── README_MODELO_HIBRIDO.md          # Detalhamento matemático do Híbrido PSO
│   ├── README_PERGUNTAS_PROFESSOR.md     # 18 perguntas e respostas para a apresentação oral
│   └── GUIA_PROJETO_E_EXECUCAO.md        # Este guia geral
├── requirements.txt                      # Dependências Python do projeto
└── README.md                             # Visão geral e roteiro dos 6 slides
```
