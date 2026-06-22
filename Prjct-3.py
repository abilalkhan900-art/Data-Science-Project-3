import numpy as np
from lightfm import LightFM
from lgihtfm.datasets import fetch_movielens

Var1 = fetch_movielens(min_rating=7.0)
model = LightFM(loss='warp')
model.fit(Var1['train'], epochs=50, num_threads=2)  
def sample_recommendation(model, data, user_ids):
    n_users, n_items = data['train'].shape
    for user_id in user_ids:
        known_positives = data['item_labels'][data['train'].tocsr()[user_id].indices]
        scores = model.predict(user_id, np.arange(n_items))
        top_items = data['item_labels'][np.argsort(-scores)]
        print("User %s" % user_id)
        print("     Known positives:")
        for x in known_positives[:3]:
            print("        %s" % x)
        print("     Recommended:")
        for x in top_items[:3]:
            print("        %s" % x)

sample_recommendation(model, Var1, [3, 25, 450])
