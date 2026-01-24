import pandas as pd
from clarans_ import CLARANS


file_path = "path/to/the/data/file"
data: pd.DataFrame = pd.read_csv(filepath_or_buffer=file_path)

model = CLARANS()
cluster_ids = model.fit_predict(X=data)




