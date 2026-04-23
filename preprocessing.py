def preprocess(df):
    
    # handle missing values
    df = df.fillna(-999)
    
    # encode categorical columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype('category').cat.codes
    
    return df
