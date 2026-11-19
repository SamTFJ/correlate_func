# correlate_func
Implementação geral de uma função de correlação para processamento de imagens.

- A máscara desliza sobre a imagem de entrada, calculando, em cada ponto, o produto interno de Frobenius entre a máscara e a região da imagem que está sob a máscara.

- A convolução, diferentemente da correlação, inverte a função g(u) = g(-u), desloca g(x-u), multiplica e integra.

# How to run
- Install poetry package manager

- Install dependencies 
```
poetry install
```

- Run test
```
poetry run python test.py
```