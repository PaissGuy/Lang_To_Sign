# Instructions for Running the Streamlit ASL App

## Running Locally

1. Clone or download the repository
```
git clone https://github.com/indiacr/Text-to-Gloss_M2M.git
cd streamlit
```

2. Install dependencies
```
pip install -r requirements.txt
```
For Linux:
```
 sudo apt install ffmpeg
```
For Windows:
```
download ffmpeg from here https://ffmpeg.org/download.html
```


3. Download/copy the [model zip file](https://drive.google.com/file/d/1ArcH5W0YdXeiIamHgnzNJvM29EUdNqAQ/view?usp=drive_link) and the [gloss2video required files](https://drive.google.com/file/d/1VfWe1pLoQyJ0oV5-81CJCaFZDdPZRoRW/view?usp=drive_link) from Google drive and put them in the **Data** folder.

4. Run the app locally
```
streamlit run app.py
```

- Your app will open in the browser at http://localhost:8501

- You can choose between three approaches of getting ASL Gloss from english sentences in the sidebar menu.

- Only the Deep Learning and Rule-Based approaches support the video generation.
