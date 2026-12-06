# Detecção de textos gerados por IA em português

Trabalho Final de MCEQ — Thiago Tranquilim, RA 23015590

## Fonte

Macko et al. (2023). MULTITuDE: Large-Scale Multilingual Machine-Generated Text Detection Benchmark. EMNLP, apêndice E, tabela 11, p. 9979. DOI https://doi.org/10.18653/v1/2023.emnlp-main.616. Acesso em 08/11/2026. PDF original sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O CSV é uma seleção e reorganização da tabela.

## Reproduzir a extração

Na pasta do repositório, com Python 3, execute:

    python -m pip install pypdf==6.21.4
    python extrair.py

O arquivo dados/multitude.pdf é a entrada original. Para recuperá-lo, baixe https://aclanthology.org/2023.emnlp-main.616.pdf nesse caminho. O script confere o SHA-256 antes de ler a tabela. A saída dados/resultados_pt.csv contém 16 linhas de dados, duas para cada gerador, em UTF-8 e com ponto decimal. Para comparar uma nova execução com a versão registrada, use git diff -- dados/resultados_pt.csv.

## Reproduzir a análise do Marco 3

Hipótese bilateral registrada no Marco 2: a diferença média de macro-F1 entre
XLM-RoBERTa-large e mBERT é zero, com treino em inglês e teste em português.
Cada um dos oito geradores forma um par e recebe o mesmo peso.

Com Python 3.12, em um ambiente virtual, execute:

    python -m pip install -r requirements-marco3.txt
    python extrair.py
    python analise.py

A pasta `resultados_marco3` recebe `resultados.json` (estatísticas com precisão
completa), `pares.csv`, `diferencas.png`, `diferencas_artigo.png` (figura na
largura de uma coluna do template final) e `diagnostico_qq.png`. A execução é
determinística e não envolve sorteio nem treinamento de modelos.

O script relata o teste t pareado bilateral planejado, o efeito em unidades de
macro-F1, o IC de 95% e d_z. Também executa a alternativa prevista, o teste
exato dos sinais, que testa a probabilidade de uma diferença positiva e não a
mesma hipótese sobre a média. Seu intervalo para a mediana usa estatísticas de
ordem e tem cobertura de 99,21875%, a menor cobertura central não aleatorizada
de pelo menos 95% disponível com oito pares. Há dois testes inferenciais, sem
exclusões de observações. A retirada de um gerador por vez é exploratória e
descritiva; não altera o conjunto principal nem seleciona resultados por p-valor.

## Interpretação e limites

A diferença média é +0,00155, com t(7) = 0,03924, p bilateral = 0,9698,
IC de 95% [-0,09186; 0,09496] e d_z = 0,0139. Não se rejeita a hipótese
nula sob os pressupostos do teste, sem demonstrar equivalência. Há quatro
diferenças positivas e quatro negativas (teste dos sinais: p = 1,0000).

O p-valor e os intervalos pressupõem independência entre geradores. Notícias
humanas compartilhadas e famílias de modelos próximas podem violar essa
condição. O teste dos sinais não resolve dependência entre pares. Se a
independência não for defensável, os valores por gerador e suas médias devem
ser interpretados como descrição desse benchmark; p-valores e intervalos
não têm garantia nominal. As configurações não foram atribuídas por sorteio
e os geradores não constituem amostra aleatória. Não há conclusão causal nem
generalização para redações acadêmicas ou versões posteriores de modelos.

Análise do Marco 3 realizada em 15/11/2026 e reexecutada para o trabalho final
em 06/12/2026. Os números derivam da execução real do código
sobre a tabela publicada; não houve geração de dados ou execução de benchmark.

## Conferência da reprodução

O script de extração exige o SHA-256
`21b718ec7f0f5fcd67fbec6009a27ba2620ef76e527637e14bdd14d8bcd1e691`
do PDF. A saída tem 16 registros e oito pares completos; não há exclusão ou
imputação no recorte. `analise.py` confere o teste t por fórmula independente
da função de teste e grava os números com precisão completa. A figura para
o artigo é apenas outra apresentação dos mesmos dados e do mesmo intervalo.

O uso de ChatGPT/Codex para apoio à redação, ao código e à conferência da
análise é declarado no artigo final. O autor deve revisar o conteúdo e saber
explicar base, desenho, teste, pressupostos e interpretação antes da entrega.
