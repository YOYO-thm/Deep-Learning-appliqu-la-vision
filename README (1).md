# Live Face Recognition

## Description
Un système complet de reconnaissance faciale en temps réel depuis un flux caméra (webcam).  
Il combine :
- **SSD-Caffe** (ResNet-10) pour détecter les visages.
- **OpenFace** (`nn4.small2.v1.t7`) pour extraire des embeddings 128 D normalisés.
- **SVM linéaire** pour la classification des visages connus et la gestion des visages inconnus.

Fonctionnalités supplémentaires :
- **Choix dynamique du dataset** au démarrage.
- **Enrôlement interactif** : capture de 15 images via webcam, intégration automatique et ré-entraînement du modèle.
- **Mesure de performances live** : FPS et latence affichés en temps réel.

## Prérequis
- Python 3.7+  
- OpenCV  
- imutils  
- scikit-learn  
- numpy  

Installez les dépendances :
```bash
pip install opencv-python imutils scikit-learn numpy
```


## Usage

### 1. Préparer ou annoter vos données

- **Option  :** Organiser vos photos dans `dataset/<NomPersonne>/`

### 2. Extraire les embeddings & entraîner
Au lancement, l’utilisateur peut choisir un autre chemin de dataset ou valider par défaut :
```bash
python enroll.py
```
- Saisie du chemin dataset (touche Entrée pour `dataset/`).
- Extraction des embeddings & entraînement du SVM.
- Proposition d’enrôlement d’une nouvelle personne.

### 3. Enrôlement interactif
Si vous répondez “o” à la question d’enrôlement :
- Saisissez le **nom** de la personne.
- Le script capture **15** images via la webcam.
- Appelle `enroll_new_person()`, qui :
  1. Crée un sous-dossier `dataset/<Nom>/`
  2. Sauvegarde les images.
  3. Relance l’extraction et l’entraînement.
  4. Affiche un message de succès.

### 4. Lancer la démo Live
```bash
python opencv_face_live_latency.py
```
- Une fenêtre s’ouvre et affiche :
  - Les boîtes de détection et les étiquettes.
  - Le **FPS** moyen et la **latence** par image.
- Appuyez sur **q** pour quitter.

## Paramètres clés
- `τ_det` = 0.50 : Seuil de confiance SSD pour conserver une détection.
- `τ_unk` = 0.50 : Seuil SVM pour classifier “Unknown” si probabilité < τ_unk.
- `C=1.0`, `kernel='linear'`, `class_weight='balanced'` pour le SVM.
- **Résolution** : visage recadré à 96×96 px avant extraction d’embeddings.


