# Optimizing a scoring function is not the same as refining a structure

Código de apoio ao manuscrito **Optimizing a scoring function is not the same as
refining a structure: a random-sampling control in local refinement of protein
complexes**.

O estudo investiga quanto do sucesso do refinamento local vem do algoritmo de
busca e quanto já é explicado pela região ao redor da pose fornecida e pela
seleção baseada em pontuação. A distinção central é entre **melhorar a função
objetivo** e **melhorar a concordância estrutural com a referência experimental**.
Neste experimento, o benefício observado foi o alívio de colisões estéricas,
enquanto a mediana da variação pareada de DockQ foi negativa em todas as condições.

## Desenho experimental

Foram avaliados 50 complexos proteína-proteína do PPI4DOCK em um desenho fatorial
2 × 2, aplicado a algoritmo genético (GA), otimização por enxame de partículas
(PSO) e busca híbrida:

| Fator | Condições |
| --- | --- |
| Extensão da região local | Estreita: ±2,5 Å de translação e ±12,5° de rotação por eixo; ampla: ±5 Å e ±25° por eixo |
| Inicialização da população | Uniforme: 100 poses aleatórias; com pose inicial (*seeded*): a pose fornecida e 99 poses aleatórias |

As duas regiões são centradas na mesma pose fornecida, com o receptor fixo e
movimento rígido do parceiro móvel.

Cada combinação de complexo, método, extensão e inicialização recebeu uma
execução, totalizando **600 buscas**, com **7.600 novas avaliações da função
objetivo geométrica por execução**. As quatro condições de cada complexo e
método usaram a mesma semente pseudoaleatória (1). A função geométrica recompensa
contatos e penaliza sobreposição atômica e separação excessiva dos centroides.

Após a busca, uma função de rescoring inspirada no Vina selecionou o vencedor
entre os candidatos retidos; essa etapa ficou fora do orçamento geométrico.
O DockQ, calculado posteriormente contra a estrutura experimental, não orientou
a busca nem a seleção. O desfecho principal foi uma pose final válida com
**DockQ ≥ 0,23**; rejeições estruturais contaram como falhas.

O **controle de amostragem uniforme**, sem otimização e sem inserir a pose
fornecida, sorteou 7.600 poses por complexo e região. Os dez melhores escores
geométricos seguiram para a mesma função de rescoring final. O controle também
mediu o DockQ de todas as **760.000 poses sorteadas**, antes de qualquer filtro
estérico, para caracterizar a qualidade das duas regiões.

## Principais resultados do manuscrito

Antes da seleção por pontuação, **87,56%** das poses sorteadas na região estreita
e **61,60%** na ampla atingiram DockQ ≥ 0,23, uma diferença de 25,96 pontos
percentuais. Após a seleção, os totais de complexos com pose final válida e
DockQ ≥ 0,23 foram:

| Método | Estreita, uniforme | Estreita, com pose inicial | Ampla, uniforme | Ampla, com pose inicial |
| --- | --- | --- | --- | --- |
| Algoritmo genético | 42/50 | 42/50 | 37/50 | 37/50 |
| PSO | 43/50 | 45/50 | 36/50 | 40/50 |
| Busca híbrida | 44/50 | 42/50 | 34/50 | 40/50 |
| Controle uniforme | 45/50 | — | 37/50 | — |

O controle é único por complexo e região, sem versão com pose inicial inserida.
Na região estreita, igualou o melhor resultado dos otimizadores (45/50).
Os algoritmos elevaram a função objetivo geométrica; a região ampla terminou
com a maior mediana dessa pontuação nas seis comparações entre método e
inicialização, embora tenha produzido menos modelos aceitáveis em cada uma.

Antes das buscas, **47/50 poses fornecidas (94%)** já atingiam DockQ ≥ 0,23,
com mediana de 0,612. Nenhuma das 14 condições (12 fatoriais e dois controles)
levou qualquer um dos três complexos abaixo do limiar a atingi-lo. A mediana da
variação pareada de DockQ, final menos inicial, foi negativa nas 14 condições.

Quando se exigiu conjuntamente DockQ ≥ 0,23 e distância mínima entre átomos dos
parceiros ≥ 1,2 Å, apenas **9/50 entradas** satisfaziam o critério, contra
**34 a 45/50 saídas**, conforme a condição. Esse resultado sustenta o alívio de
colisões como benefício medido neste conjunto, sem demonstrar ganho de precisão
estrutural em relação à pose inicial.

## Interpretação e limites

Os resultados descrevem uma pipeline com objetivo geométrico e rescoring final
que, neste cenário, não converteram ganhos de pontuação em maior concordância
com a referência experimental. O desenho não separa a contribuição de cada
uma dessas duas etapas para a redução de DockQ. Os conjuntos enviados ao
rescoring também diferem: o controle retém dez poses, enquanto os otimizadores
retêm de uma a dez poses distintas.

A maior parte das entradas já era aceitável por DockQ, e a origem de suas
orientações em relação à referência experimental não pôde ser estabelecida
independentemente. Houve uma única semente pseudoaleatória por condição.
As 760.000 poses são observações agrupadas em 50 complexos. Assim, os resultados
não estabelecem desempenho de docking global, recuperação de poses inicialmente
ruins ou superioridade geral de um otimizador.

O manuscrito apresenta ainda, no Online Resource 1, um experimento secundário em
outros complexos com uma regra calibrada de seleção de resultados da região
estreita. Esse experimento é separado do fatorial e do controle descritos acima.

## Conteúdo

- `src/`: motor DockingPP, aplicação, calibração, avaliação e interface.
- `scripts/`: coleta, controles, análises e reprodução das execuções.
- `tests/`: testes automatizados com exemplos sintéticos criados durante os testes.
- `configs/`: receitas e parâmetros de execução.
- `requirements-*.txt` e `pyproject.toml`: dependências.

O arquivo interno `factorial_v5.bundle` contém somente fontes/configurações
históricas usadas pelo motor para preservar a reprodução do estudo. Seus
arquivos são conferidos por SHA-256 durante o carregamento.

### Escopo dos scripts

Os scripts mantidos incluem coleta e análise fatorial, controle aleatório,
trajetórias da função objetivo, linhagem da pose inicial e comparações de DockQ
e colisões antes e depois das buscas. Também permanecem os comandos de
preparação, validação e empacotamento do experimento secundário de calibração,
além das verificações de execução e reprodução do motor.

Foram retirados oito utilitários sem chamadas no aplicativo, nos comandos atuais
ou nos scripts de reprodução mantidos: dois reconstruíam os fontes do motor a
partir de um ZIP externo; seis executavam diagnósticos exploratórios de pilotos
antigos. Também foram removidas três páginas antigas sem ligação com a interface
atual e os testes exclusivos dessas páginas.

Dados moleculares, modelos treinados, registro de exposição dos dados,
resultados, manuscritos, PDFs, ambientes Python e caches não estão incluídos.
As análises e predições que dependem desses materiais exigem fornecê-los
separadamente. Referências a caminhos de estudos nos scripts são preservadas.
Este repositório não contém o pacote completo de reprodução dos dados do artigo.
O manuscrito descreve os dados das execuções e das análises nos Online Resources
2 e 4, e as tabelas suplementares S1–S8 no Online Resource 3; esses materiais não
estão incluídos nesta cópia de código.

## Instalação no Windows

Ambiente de origem: Python 3.12. Os fontes originais são preservados sem
normalização de finais de linha, pois o motor verifica hashes dos arquivos.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements-baseline.txt -e ".[dev]"
.\.venv\Scripts\python.exe iniciar_sistema.py --check
.\iniciar_sistema.cmd
```

O avaliador DockQ oficial usa um ambiente separado, conforme
`requirements-dockq-standard.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install --target .local/dockq_standard_runtime -r requirements-dockq-standard.txt
```

## Verificação e comandos

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m docking_confidence --help
.\.venv\Scripts\python.exe scripts/revision_random_control.py --help
.\.venv\Scripts\python.exe scripts/revision_convergence.py --help
.\.venv\Scripts\python.exe scripts/revision_seed_replay.py --help
```

As entradas científicas devem ser fornecidas separadamente. O repositório
preserva as implementações e não inicia coletas ao ser instalado.
