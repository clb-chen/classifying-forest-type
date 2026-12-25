url = 'LIPCB_Understory_Dataset_v1.csv'

import pandas as pd
df = pd.read_csv(url)

df = df.drop(columns=['Plot', 'TSLFCat'])
df.to_csv('cleaned_csv')