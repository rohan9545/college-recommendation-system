# College Recommender System

A machine learning-powered web application that recommends colleges to students based on their academic profile, preferences, and eligibility criteria.

## 🚀 Features

- **Personalized Recommendations**: Get top 5 college recommendations based on your rank, percentage, category, gender, course preference, and college type
- **Machine Learning Powered**: Uses Random Forest classifier trained on historical admission data
- **Web Interface**: User-friendly web application with responsive design
- **REST API**: Programmatic access through RESTful API endpoints
- **Real-time Predictions**: Instant recommendations with confidence scores
- **Comprehensive Validation**: Input validation ensures data integrity

## 🛠️ Technologies Used

- **Backend**: Python Flask
- **Machine Learning**: Scikit-learn (Random Forest Classifier)
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: Pandas, NumPy
- **Model Persistence**: Pickle
- **Web Framework**: Flask-WTF (for forms)

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## 🔧 Installation

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd DSY_College_Recommender
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model file is present**:
   - The `college_recommender_model.pkl` file should be in the same directory as `app.py`

## 🚀 Usage

### Running the Web Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://127.0.0.1:5000
   ```

3. **Fill out the recommendation form** with your details:
   - Rank (1-100000)
   - Percentage (0-100)
   - Category (GOPEN, EWS, etc.)
   - Gender (General/Ladies)
   - Course Name
   - College Type

4. **Click "Get Recommendations"** to see your personalized college suggestions

### API Usage

The application provides REST API endpoints for programmatic access:

#### Get Categories
```bash
GET /api/categories
```

#### Get Courses
```bash
GET /api/courses
```

#### Get College Types
```bash
GET /api/college-types
```

#### Make Prediction
```bash
POST /api/predict
Content-Type: application/json

{
  "rank": 1000,
  "percentage": 92.5,
  "category": "GOPEN",
  "gender": "General",
  "course_name": "Computer Science and Engineering",
  "college_type": "Government Autonomous"
}
```

**Response:**
```json
{
  "success": true,
  "recommendations": [
    {
      "rank": 1,
      "college_name": "Government College of Engineering, Amravati",
      "confidence": 62.41
    }
  ],
  "input_data": {...}
}
```

## 📁 Project Structure

```
DSY_College_Recommender/
├── app.py                      # Main Flask application
├── college_recommender_model.pkl  # Trained ML model
├── requirements.txt            # Python dependencies
├── templates/
│   ├── index.html             # Main form page
│   └── results.html           # Results display page
├── static/
│   └── style.css              # CSS stylesheets
└── README.md                  # This file
```

## 🎯 How It Works

1. **Data Collection**: Student inputs their academic profile
2. **Preprocessing**: Categorical data is encoded using LabelEncoders
3. **Prediction**: Random Forest model predicts college probabilities
4. **Ranking**: Top 5 colleges are ranked by prediction confidence
5. **Display**: Results are presented with college names and confidence scores

## 🔍 Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: Rank, Percentage, Category, Gender, Course, College Type
- **Target**: College recommendations with confidence scores
- **Training Data**: Historical admission patterns from Maharashtra engineering colleges

## 🧪 Testing

Run the included test scripts to verify functionality:

```bash
# Test model loading
python test_model.py

# Test form submission
python test_form.py

# Test API endpoints
python test_api.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section below
2. Review the error logs in the console
3. Ensure all dependencies are installed correctly

## 🔧 Troubleshooting

### Common Issues:

1. **Model not loading**: Ensure `college_recommender_model.pkl` is in the correct directory
2. **Port already in use**: Change the port in `app.py` or kill the process using port 5000
3. **Import errors**: Install missing dependencies with `pip install -r requirements.txt`
4. **Prediction errors**: Check that input values match the expected categories

### Debug Mode:

The application runs in debug mode by default. Check the console output for detailed error messages and debug information.

## 🎓 About

This college recommender system helps students make informed decisions about their engineering education by providing data-driven recommendations based on their academic standing and preferences. The system is particularly useful for students appearing for Maharashtra engineering entrance examinations.

---

**Note**: This is an educational project demonstrating machine learning applications in education. Always consult with educational counselors and verify information from official sources before making important decisions.
