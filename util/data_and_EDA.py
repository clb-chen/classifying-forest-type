import pandas as pd
import seaborn as sns

# 1. import data
url = 'LIPCB_Understory_Dataset_v1.csv'
df = pd.read_csv(url)

df = df.drop(columns=['Plot', 'TSLFCat'])
df.to_csv('cleaned_csv')

# 2. EDA: forest type distribution
p = sns.histplot(data=df, x='FT', hue='FT')
p.set_xlabel('Forest Type')
p.set_title(f'Distribution of Forest Type')

fig = p.get_figure()
fig.savefig('../Plots/EDA/FT_dist.png')
