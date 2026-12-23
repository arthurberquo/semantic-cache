# Lab: cache semântico

## 1. Previsão (antes de rodar)

| # | pergunta | meu palpite | por quê |
|---|---|---|---|
| 1 | Com o limiar 0,90, que porcentagem das chamadas o cache evita? | | |
| 2 | E que porcentagem dos acertos do cache devolve a resposta errada? | | |
| 3 | Aceitando no máximo 1% de respostas erradas, ainda dá para cortar a conta pela metade, como diz o vídeo? | | |

## 2. Mão na massa

As duas ficam em `src/semantic_cache/matching.py`. A docstring traz as regras.

1. `best_match`: qual resposta guardada serve?
2. `pick_threshold`: qual limiar respeita o limite de erro?

Teste: `uv run pytest`

## 3. Experimento

`uv run python -m evaluation.replay`. A curva completa fica em
`evaluation/results/replay.json`.

## 4. Previsão x realidade

| # | palpite | real | o que eu não tinha considerado |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## 5. Explique com suas palavras

- Por que escolher o limiar no treino e medir no teste?
- Quando um acerto do cache é pior que uma chamada paga?
