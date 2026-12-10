# GRECCAR

## Le projet

GRECCAR étudie la réponse au traitement néoadjuvant du cancer du rectum. L’objectif est d’aider l’équipe médicale à discuter du **Watch & Wait**, une stratégie de surveillance visant à préserver le rectum chez certains patients qui présentent une réponse clinique complète après traitement.

Le dépôt relie trois parties du projet.

- **Analyse des cohortes.** Les notebooks préparent et explorent une table de 116 dossiers issus d’INCAGI et TRIUNITE. Elle permet de comparer les mesures disponibles avant et après traitement, notamment le RECIST.
- **Modèles.** XGBoost et le Deep Learning utilisent les variables tabulaires du dossier. Pour INCAGI et TRIUNITE, le Deep Learning repose sur un ensemble de 15 réseaux et une correction endoscopique apprise. RECTA-SEG traite les IRM pour délimiter le rectum et la tumeur. La segmentation est affichée séparément dans la version actuelle.
- **Interface.** Le site permet d’ouvrir un dossier, de comparer les résultats des deux modèles tabulaires, de consulter l’imagerie et de retrouver les analyses dans l’historique. Docker démarre ensemble l’interface React et l’API Python.

## Prérequis et téléchargements

| À installer | Pour quoi faire |
|---|---|
| [Git](https://git-scm.com/downloads/win) | Cloner le dépôt privé. |
| [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) | Lancer le site et le test complet. Sous Linux, utiliser Docker Engine et le [plugin Compose](https://docs.docker.com/compose/install/). |
| [Python 3.12 en 64 bits](https://www.python.org/downloads/windows/) | Exécuter les notebooks et les tests. |
| [VS Code](https://code.visualstudio.com/download) avec les [extensions Python et Jupyter](https://code.visualstudio.com/docs/datascience/jupyter-notebooks), ou [JupyterLab](https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html) | Ouvrir les notebooks. Installer `ipykernel` avec `python -m pip install ipykernel` si l’éditeur le demande. |
| [Node.js](https://nodejs.org/en/download/) | Seulement pour reconstruire le frontend. Dans `frontend/`, lancer `npm ci` puis `npm run build`. |

### Ce qui se récupère automatiquement

- Le clone fournit les données suivies, les poids et le frontend compilé.
- Au premier démarrage, Docker télécharge ses images et installe les bibliothèques de l’application dans ces images. Les démarrages suivants peuvent réutiliser les fichiers déjà récupérés.
- Les notebooks 01, 02 et 06 utilisent [les dépendances communes](requirements-notebooks.txt). Le 03 et le 04 installent aussi les [dépendances tabulaires historiques](training/tabulaire/requirements_reference.txt), [tabulaires V2](training/tabulaire/requirements_v2.txt) ou [vision](training/vision/requirements_vision.txt). Le test complet installe ses propres dépendances quand elles manquent.

## Démarrer le site

Ouvrir la racine du dépôt dans VS Code, démarrer Docker Desktop et lancer **Tout exécuter** dans [05 Lancement du site](notebooks/05_lancer_site.ipynb) avec le noyau Python 3.12. Le notebook vérifie l’API et ouvre le navigateur. La commande ci-dessous permet aussi de démarrer le site depuis le terminal.

```powershell
docker compose up --build --wait
```

Le premier démarrage peut prendre quelques minutes. Le site écoute sur le port 3901. [Ouvrir GRECCAR](http://127.0.0.1:3901)

Si la page ne s’ouvre pas, vérifier les services et l’API dans PowerShell.

```powershell
docker compose ps
Invoke-RestMethod http://127.0.0.1:3901/api/health
```

L’API doit renvoyer `status: ok`. Pour consulter les messages Docker, lancer `docker compose logs --tail=80`. Pour arrêter le site en conservant ses données, lancer `docker compose down`.

## Accès administrateur

**Connexion de démonstration locale.** Identifiant `admin`, mot de passe `predicare1313!`. Sur une installation déjà personnalisée, utiliser son propre mot de passe. Une fois le site démarré, cette commande permet de créer un compte ou de modifier son mot de passe.

```powershell
docker compose exec backend python -m app.cli create-admin
```

Saisir l’identifiant, puis un mot de passe d’au moins 14 caractères et sa confirmation.

## Ouvrir les notebooks

Sélectionner Python 3.12 et lancer les cellules dans l’ordre.

| Notebook | Utilisation |
|---|---|
| [01 Nettoyage](notebooks/01_nettoyage.ipynb) | Vérifie les sources et génère `data/processed/cohortes_116.csv`. |
| [02 Analyse](notebooks/02_analyse.ipynb) | Explore la table produite par le 01 et les données post-traitement. |
| [03 Entraînement tabulaire](notebooks/03_entrainement.ipynb) | Rejoue la validation croisée. Les plis d’entraînement utilisent 632 dossiers de cinq cohortes. Les scores hors pli portent sur 116 dossiers INCAGI et TRIUNITE. |
| [04 Entraînement vision](notebooks/04_entrainement_vision.ipynb) | Réentraîne la segmentation sur DTAV. Dans la première cellule, choisir `PERIPHERIQUE = "auto"`, `"cpu"`, `"xpu"` ou `"cuda"`. |
| [05 Lancement du site](notebooks/05_lancer_site.ipynb) | Démarre Docker et ouvre le site avec les données et poids livrés. Exécution autonome. |
| [06 Résultats](notebooks/06_resultats.ipynb) | Affiche l’AUC, la sensibilité, la spécificité et le Dice à partir des résultats livrés. Exécution autonome. |

## Données livrées

| Emplacement | Contenu |
|---|---|
| `backend/app/reference_patients.json` | 632 dossiers harmonisés pour le site et le notebook 03. |
| `data/raw/triunite_clinical.xlsx` | Tableur source pour vérifier le RECIST. [Dépôt TRIUNITE](https://zenodo.org/records/13439692) |
| `backend/library_images/` | 212 images et le manifeste de la galerie. |
| `data/raw/dtav/` | 212 IRM et 212 masques préparés. `splits_local.csv` conserve le découpage 118 / 40 / 54. `manifest_local.csv` et `masques_source/` permettent de préparer à nouveau les masques. |

La source brute INCAGI est disponible auprès de Mendeley Data. [Source INCAGI](https://data.mendeley.com/datasets/75vdm7phv9/1)

## Consulter les résultats

Le [notebook 06](notebooks/06_resultats.ipynb) affiche les tableaux enregistrés de tabulaire et de segmentation. Si des essais locaux sont terminés, il affiche aussi le plus récent de chaque type.

| Modèle tabulaire | AUC | Sensibilité | Spécificité |
|---|---:|---:|---:|
| XGBoost | 0,858 | 58,6 % | 87,0 % |
| Deep Learning | 0,8745 | 76,90 % | 89,73 % |

Ces chiffres portent sur les 116 dossiers INCAGI et TRIUNITE en validation hors pli, à l’objectif de spécificité de 85 %. XGBoost conserve le protocole historique de cinq graines, cinq plis externes et deux plis internes. Le Deep Learning utilise dix graines (cinq à cinq plis externes et cinq à quatre plis externes), avec deux plis internes. La correction endoscopique et les seuils du Deep Learning sont ajustés sur les prédictions hors pli internes. Sa Balanced Accuracy moyenne est de 83,32 %. Les mêmes 116 dossiers sont évalués à chaque graine ; il ne s’agit pas d’une validation indépendante des poids finaux. [Résultats XGBoost](reports/reference/tabulaire_reference.csv) · [Résultats Deep Learning](reports/reference/tabulaire_v2_moyenne.csv)

Sur les 54 cas DTAV de test, le Dice moyen est de 0,683 pour le rectum et de 0,644 pour la tumeur. [Résultats de segmentation](reports/reference/vision_reference.json)

## Relancer un entraînement

**Tabulaire.** Ouvrir le notebook 03 avec Python 3.12. Le notebook lit l’export historique livré et sa dernière cellule lance le [code d’entraînement V2](training/tabulaire/train_v2.py), qui reproduit la validation croisée et exporte les poids des 15 réseaux dans `backend/app/models/ensemble_v2.json`. Si les fichiers de référence historiques sont rangés ailleurs, renseigner leur dossier ou leur ZIP dans `ARCHIVE`. Les résultats sont écrits sous `reports/private/tabulaire/`. Les poids livrés permettent de lancer le site sans réentraînement.

**Vision.** Pour installer la variante Intel à la première utilisation, choisir `"xpu"` et utiliser les pilotes compatibles. Le notebook accepte aussi CUDA avec un GPU NVIDIA compatible. Le plafond est de 60 époques, avec un arrêt après 12 époques sans amélioration. Redémarrer le noyau avant de changer de variante si PyTorch est déjà chargé. Pour déployer un nouveau modèle vision, valider le candidat puis remplacer ensemble son fichier `best_model.pt` et son `config.json`. [Prérequis Intel XPU](https://docs.pytorch.org/get-started/additional-platforms/) · [Pilotes NVIDIA](https://www.nvidia.com/fr-fr/drivers/)

Les sorties vision sont écrites sous `reports/private/vision/`. Pour préparer à nouveau les masques avant l’entraînement, pointer `ENTREE_DTAV` vers `manifest_local.csv` dans la première cellule du 04.

## Rejouer les tests

Démarrer Docker puis lancer le test depuis la racine du dépôt.

```powershell
python tests/test_notebooks.py --smoke
```

Sous Windows, utiliser `py -3.12` à la place de `python` si plusieurs versions sont installées. Le test vérifie les données, les résultats, un entraînement court tabulaire et vision, puis le site et l’API. Il génère ses propres images vision et fonctionne sur CPU. Le résultat attendu est **`Ran 10 tests`**, suivi de **`OK`**.

Pour lancer uniquement les six tests rapides, installer d’abord les dépendances communes puis lancer ces deux commandes.

```powershell
python -m pip install -r requirements-notebooks.txt
python -m unittest discover -s tests -v
```

On peut vérifier la démo en ouvrant la catégorie spéciale **DEMO** dans le site. Elle contient quatre dossiers de démonstration avec IRM associées, permettant de présenter les différents résultats des modèles : vert/vert, rouge/rouge, résultats discordants et données insuffisantes. Les associations IRM-patient sont fictives. Lancer l’analyse puis retrouver son entrée dans Parcours de soins.
