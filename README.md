# Projet Phase 3 – Prédiction du churn chez SyriaTel
Prédiction du churn chez SyriaTel : Projet de détection des clients à risque de désabonnement. Prétraitement des données, modèles de classification (Logistic Regression, Random Forest), évaluation (accuracy, ROC-AUC, recall, F1) et recommandations pour actions de rétention.

## 1. Contexte
SyriaTel souhaite identifier les clients susceptibles de se désabonner afin de réduire la perte financière liée à la faible fidélité. Ce projet vise à construire et évaluer plusieurs modèles de classification pour prédire le churn, avec des visualisations et interprétations compréhensibles pour un public non technique.

## 2. Données
- Caractéristiques démographiques et localisation (`state`, `area code`)  
- Services souscrits (`international plan`, `voice mail plan`)  
- Usage téléphonique (`total day minutes`, `total eve minutes`, `total night minutes`, `total intl minutes`)  
- Interactions avec le service client (`customer service calls`)  
- Variable cible : `churn` (0 = fidèle, 1 = risque de départ)  

## 3. Pré-traitement
- Nettoyage des données manquantes  
- Encodage des variables catégorielles  
- Standardisation des variables numériques pour la régression logistique  
- Séparation en **train/test** (~70/30)

## 4. Modèles construits
### 4.1 Logistic Regression (Baseline)
- Simple et interprétable  
- Metrics : Accuracy 0.862, ROC-AUC 0.808, Recall 0.247, F1 0.343  

### 4.2 Logistic Regression (Optimisée)
- Hyperparamètres optimisés via GridSearchCV (`C=1`, `penalty='l2'`, `solver='liblinear`)  
- Metrics : Accuracy 0.861, ROC-AUC 0.808, Recall 0.247, F1 0.340  

### 4.3 Random Forest
- Capture relations non linéaires  
- Meilleur recall pour détecter les clients à risque  
- Metrics : Accuracy 0.861, ROC-AUC 0.847, Recall 0.603, F1 0.556  

## 5. Indicateurs de performance
- **Accuracy** : proportion de prédictions correctes  
- **ROC-AUC** : capacité à séparer churners et non-churners  
- **Recall (classe churn)** : proportion de churners correctement identifiés  
- **F1-score (classe churn)** : compromis recall/précision  

## 6. Interprétation métier
- Random Forest recommandé pour la détection proactive  
- Variables importantes : `customer service calls`, `international plan`, `total day minutes`  
- Actions possibles : contacter clients à risque, offres personnalisées

## 7. Limitations
- Données historiques → mise à jour régulière nécessaire  
- Risque de biais selon profils de clients  
- Seuil de décision à ajuster selon budget campagnes  

## 8. Prochaines étapes
- Tester Gradient Boosting / XGBoost  
- Rééquilibrage des classes avec SMOTE  
- Optimisation du seuil classification pour compromis recall/precision

## 9. Instructions pour exécuter le notebook
1. Installer les dépendances : `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`  
2. Charger le fichier CSV  
3. Exécuter les cellules dans l’ordre : pré-traitement → modèles → évaluation → visualisations
