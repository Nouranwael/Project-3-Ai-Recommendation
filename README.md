# Project 3: AI Recommendation Logic

## Project Goal
Create a simple recommendation system based on user preferences.

## Selected Approach
This project uses a **Content-Based Filtering** approach.  
The system compares the user's interests with item attributes such as title, category, tags, and description.

## Algorithm Used
The recommendation engine uses:

1. **User Input**  
   The user enters at least 3 interests.

2. **TF-IDF Vectorization**  
   The system converts item text and user interests into numerical vectors.

3. **Cosine Similarity**  
   The system calculates how close the user's preference vector is to each item vector.

4. **Sorting and Filtering**  
   Items are ranked by similarity score and the Top-N results are displayed.

## Files
- `ai_recommendation_project3.py`: Main Python code.
- `items_dataset.csv`: Dataset used by the recommendation system.
- `sample_output.txt`: Example run.

## How to Run
Install the required libraries:

```bash
pip install pandas scikit-learn
```

Run the project:

```bash
python ai_recommendation_project3.py
```

## Example Input
```text
python, ai, automation
```

## Example Output
The system returns the top matching courses with a percentage match score.

## Cold Start Handling
If the user enters interests that do not match any item, the system displays a message asking for more specific interests.
