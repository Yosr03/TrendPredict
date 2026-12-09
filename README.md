# TrendPredict

## Web Mining & Market Intelligence

Projet academique - Fouille de donnees massives - IRM-3
Auteur : Yosr Fourati - 2026

## Presentation

TrendPredict est une solution decisionnelle combinant Web Mining,
Text Mining, Machine Learning et Power BI.

Le projet exploite les donnees historiques du commerce electronique
bresilien Olist pour analyser les ventes, la satisfaction client,
la logistique et les tendances emergentes dans les avis clients.

## Methodologie CRISP-DM

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment

## Technologies

- Python 3.11.9
- Pandas et NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Power BI Desktop
- Power Query
- DAX
- Deneb / Vega-Lite

## Web Mining

- Nettoyage et preparation NLP en portugais
- Stopwords et stemming Snowball
- Bag of Words et TF-IDF
- DummyClassifier comme baseline
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM
- K-Means et classification hierarchique Ward
- Truncated SVD et PCA
- Topic Modeling avec LDA
- Detection exploratoire des tendances temporelles

## Resultats principaux

| Indicateur | Resultat |
|---|---:|
| Avis clients | 99 224 |
| Corpus NLP | 40 761 |
| Accuracy test | 80,01 % |
| F1 macro test | 66,38 % |
| Clusters K-Means | 10 |
| Themes LDA | 5 |
| Avis thematises | 40 592 |
| Couverture LDA | 99,59 % |
| Signaux haussiers | 17 |
| Signaux baissiers | 17 |

## Dashboard Power BI

Six pages interactives :

1. Vue d'ensemble strategique
2. Analyse commerciale
3. Analyse des clients
4. Performance logistique
5. Web Mining Lab
6. Trend Radar

## Structure du projet

- data/raw : datasets originaux
- data/processed : donnees preparees
- data/powerbi : exports analytiques
- models : modeles sauvegardes
- notebooks : notebooks
- src : scripts Python
- powerbi : dashboard PBIX et assets
- reports : figures, metriques et documentation

## Installation

Utiliser Python 3.11.9.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m nltk.downloader stopwords

## Execution

Placer les neuf fichiers CSV Olist dans data/raw.

Executer les scripts du dossier src dans leur ordre numerique.

Ouvrir ensuite powerbi/TrendPredict.pbix avec Power BI Desktop.

Adapter les chemins des sources Power Query si necessaire.

## Dataset

Brazilian E-Commerce Public Dataset by Olist

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Les donnees restent soumises aux conditions de leur source.

## Validation

- Validation syntaxique des six scripts Python
- Verification des dependances
- Verification de l'encodage portugais
- Validation de l'integrite des donnees
- Reproductibilite des predictions sauvegardees
- Validation des modeles LDA
- Validation des filtres et interactions Power BI

Tous les controles techniques effectues ont reussi.

## Limites scientifiques

Les labels de sentiment sont derives des notes clients.
Les tendances detectees sont historiques et exploratoires.
Les associations observees ne prouvent pas de causalite.
Les clusters presentent une separation relativement faible.

## Auteur

Yosr Fourati
IRM-3 - 2026
Module : Fouille de donnees massives
