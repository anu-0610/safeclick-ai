SafeClick AI - deploy to a public link (Streamlit Community Cloud, free)

Files in this folder (upload ALL of them to GitHub, in the main folder of the repo):
  app.py, features.py, model_loader.py, model.pkl, requirements.txt, data/urls.csv
  train.py, make_sample_data.py, requirements_full.txt  (only for training on your laptop)

Steps
1. github.com -> sign in -> New repository -> name: safeclick-ai -> Public -> Create.
2. "uploading an existing file" -> drag everything from this folder (include the data folder) -> Commit.
3. share.streamlit.io -> sign in with GitHub -> Create app.
4. Repository: safeclick-ai, Branch: main, Main file path: app.py -> Deploy.
5. After 2-5 minutes you get a link like https://your-name-safeclick.streamlit.app

Run on your laptop:  python -m pip install -r requirements.txt
                     python -m streamlit run app.py
If model.pkl cannot be loaded on the cloud (different scikit-learn version),
model_loader.py trains a new model from data/urls.csv automatically.
