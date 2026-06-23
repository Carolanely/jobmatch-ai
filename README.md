# JobMatch AI — Projeto Final E2E de Machine Learning

## O que é este projeto?

O **JobMatch AI** é uma solução de Machine Learning para recomendar vagas de emprego a partir do perfil ou currículo de uma pessoa candidata.

A solução calcula:

- Score de aderência entre currículo e vaga.
- Classificação automática: Fit ou No Fit.
- Ranking das Top‑5 vagas mais compatíveis.
- Skills compatíveis e skills faltantes.
- Sugestão de desenvolvimento profissional.
- Faixa salarial estimada.

## Arquivos da entrega

- `JobMatch_AI.ipynb`: notebook principal para abrir no Google Colab.
- `app_streamlit_jobmatch.py`: interface em Streamlit: https://jobmatch-ai-projet.streamlit.app/
-  `Video da Apresentação`:
- `requirements.txt`: dependências do projeto.
- `README_ENTREGA.md`: este guia de entrega.

## Como executar no Google Colab

1. Abra o Google Colab.
2. Faça upload do arquivo `JobMatch_AI_Projeto_Final_Colab.ipynb`.
3. Execute as células em ordem.
4. O notebook já vem com uma base demo, então roda mesmo sem Kaggle.
5. Para usar dados reais, altere `USE_REAL_DATA = True` no notebook e configure o acesso ao Kaggle.

## Como executar o Streamlit localmente

```bash
pip install -r requirements.txt
streamlit run app_streamlit_jobmatch.py
```

## Técnicas utilizadas

- NLP com TF‑IDF.
- Similaridade por cosseno.
- Classificação supervisionada com Regressão Logística, SVM Linear e Random Forest.
- Regressão salarial com Random Forest Regressor.
- Extração simples de skills por vocabulário controlado.

## Observação ética

O sistema deve ser usado como apoio à decisão, não como ferramenta final de contratação. A classificação Fit/No Fit representa uma estimativa baseada em texto, podendo sofrer influência da qualidade dos dados e do modo como o currículo foi escrito.
