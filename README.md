# Algorithm:
The algorithm first applies thresholding to the image, blacking out the stars below a certain threshold. Then it detects the 3 brightest stars in the image(the larger the star is i.e. the more pixels it covers, the brighter it is) and forms a triangle between them. Then, the angles of this triangle are measured and stored as the template for that constellation. For an unknown image, it repeats the same steps as above, and then compares the angles of the unknown image with the angles of the known templates, and predicts the constellation for which the error between predicted angles and template angles is minimum.


## Running the Project
Install dependencies:
```bash
pip install -r requirements.txt
```

Run constellation recognition from the CLI:
```bash
python constellation_recognizer.py --all-tests
python constellation_recognizer.py --image "Constellations_test_images/Orion.jpg" --save-overlay orion_detected.png
```

Launch the Streamlit web app:
```bash
streamlit run app.py
```

Run the automated test suite:
```bash
pytest
```

