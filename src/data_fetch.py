import spotipy
from pydantic import BaseModel
import pandas
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv

load_dotenv()

# define minimal class for song data
class Song(BaseModel):
    title: str
    artist: str

# authenticate with spotify api
sp = spotipy.Spotify(
    auth_manager=SpotifyOAuth(scope="user-top-read")
)

# get top 400 tracks using spotify api w pagination
tracks = []
for offset in range(0, 400, 50):
    results = sp.current_user_top_tracks(
        limit=50,
        offset=offset,
        time_range="long_term"
    )

    tracks.extend(results["items"])

# take only minimal relevant fields
songs = []
for track in tracks:
    songs.append(Song(title=track["name"], artist=track["artists"][0]["name"]))

# songs -> df -> csv
df = pandas.DataFrame([song.model_dump() for song in songs])
df.to_csv("data/songs.csv", index=False)

print(f"Exported {len(df)} tracks.")