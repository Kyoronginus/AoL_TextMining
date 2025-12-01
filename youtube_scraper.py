import os
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('YOUTUBE_DATA_API_KEY')
SEARCH_QUERY = 'dampak kecerdasan buatan pendidikan Indonesia'
MAX_VIDEOS_TO_SCRAPE = 50
MAX_COMMENTS_PER_VIDEO = 10000

def get_youtube_client():
    return build('youtube', 'v3', developerKey=API_KEY)

def search_videos(query, max_results=5):
    """Searches for videos matching the query."""
    youtube = get_youtube_client()
    videos = []
    
    print(f"Searching for videos with query: '{query}'...")
    try:
        request = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=max_results,
            regionCode="ID",
            relevanceLanguage="id"
        )
        response = request.execute()
        
        for item in response['items']:
            video_id = item['id']['videoId']
            title = item['snippet']['title']
            print(f"Found: {title} ({video_id})")
            videos.append({'video_id': video_id, 'title': title})
            
    except HttpError as e:
        print(f"An HTTP error occurred during search: {e.resp.status} {e.content}")
        
    return videos

def get_video_comments(video_id, video_title, max_results=100):
    """Scrapes comments from a specific video."""
    youtube = get_youtube_client()
    comments = []
    
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            textFormat="plainText"
        )

        pbar = tqdm(total=max_results, desc=f"Scraping {video_id[:10]}...", leave=False)
        
        while request and len(comments) < max_results:
            response = request.execute()

            for item in response['items']:
                comment = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    'video_id': video_id,
                    'video_title': video_title,
                    'author': comment['authorDisplayName'],
                    'text': comment['textDisplay'],
                    'like_count': comment['likeCount'],
                    'published_at': comment['publishedAt']
                })
                pbar.update(1)
                if len(comments) >= max_results:
                    break

            if 'nextPageToken' in response and len(comments) < max_results:
                request = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=100,
                    textFormat="plainText",
                    pageToken=response['nextPageToken']
                )
            else:
                break
        
        pbar.close()

    except HttpError as e:
        print(f"Could not scrape video {video_id} (might have comments disabled): {e}")
    
    return comments

if __name__ == "__main__":
    if API_KEY == 'YOUR_API_KEY_HERE':
        print("ERROR: Please replace 'YOUR_API_KEY_HERE' with a valid YouTube Data API Key.")
    else:
        # 1. Find Videos
        videos = search_videos(SEARCH_QUERY, max_results=MAX_VIDEOS_TO_SCRAPE)
        
        all_data = []
        
        # 2. Scrape Comments
        for video in videos:
            video_comments = get_video_comments(
                video['video_id'], 
                video['title'], 
                max_results=MAX_COMMENTS_PER_VIDEO
            )
            all_data.extend(video_comments)
            
        # 3. Save Data
        if all_data:
            df = pd.DataFrame(all_data)
            output_file = "youtube_comments_raw.csv"
            df.to_csv(output_file, index=False)
            print(f"\nSUCCESS: Scraped {len(df)} comments from {len(videos)} videos.")
            print(f"Data saved to: {output_file}")
            print(df.head())
        else:
            print("No comments found.")
