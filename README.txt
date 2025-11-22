Streamlit-ready demo project for facial expression model.
Put your dataset under D:/images with train/<label> and validation/<label> folders.
Run create_labels_and_splits_updated.py to generate CSVs.
Then train with: python train_expression_model.py
After training, run the app: streamlit run streamlit_app.py
