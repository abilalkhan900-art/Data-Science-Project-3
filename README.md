Movie Recommendation System

This project builds a simple movie recommendation system using the LightFM library and the MovieLens dataset. The model learns user preferences and recommends movies based on previous interactions.

Technologies
Python
NumPy
LightFM
MovieLens Dataset
Installation
pip install numpy lightfm
Usage

Run the script:
python movie_recommender.py

The program:
Loads the MovieLens dataset
Trains a LightFM model using WARP loss
Generates recommendations for selected users
Displays liked movies and recommended movies
How It Works
Load Dataset
data = fetch_movielens(min_rating=7.0)
#Only movies rated 7.0 or higher are treated as positive interactions.

Train Model
model = LightFM(loss='warp')
model.fit(data['train'], epochs=50, num_threads=2)
Generate Recommendations
The model predicts scores for all movies and returns the highest-ranked recommendations for each user.
