# app.py - Complete Flask Application for College Recommender System

from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pickle
import pandas as pd
import numpy as np
import os
from datetime import timedelta

app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this!
app.permanent_session_lifetime = timedelta(hours=1)

# ============================================================================
# LOAD ML MODEL AND ENCODERS
# ============================================================================

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'college_recommender_model.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f)

    model = model_package['model']
    encoders = model_package['encoders']
    feature_columns = model_package['feature_columns']
    print("✓ Model loaded successfully!")
    print(f"DEBUG: model type: {type(model)}, is None: {model is None}")
    print(f"DEBUG: encoders type: {type(encoders)}, is None: {encoders is None}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None
    encoders = None

# ============================================================================
# DROPDOWN OPTIONS DATA
# ============================================================================

CATEGORIES = [
    "DEFOPEN", "EWS", "GOPEN", "GOBC", "GSC", "GST", "GSEBC", 
    "LOPEN", "LOBC", "LST", "LSEBC", "LSC", "MI", "PWDOPEN", "TFWS"
]

COURSES = [
    "5G",
    "Artificial Intelligence (AI) and Data Science",
    "Artificial Intelligence and Data Science",
    "Artificial Intelligence and Machine Learning",
    "Chemical Engineering",
    "Civil Engineering",
    "Computer Engineering",
    "Computer Science and Design",
    "Computer Science and Engineering",
    "Computer Science and Engineering (IoT)",
    "Computer Science and Engineering(Artificial Intelligence and Machine Learning)",
    "Computer Science and Engineering(Data Science)",
    "Electrical Engg[Electronics and Power]",
    "Electrical Engineering",
    "Electronics and Computer Engineering",
    "Electronics and Telecommunication Engg",
    "Food Technology",
    "GOPEN",
    "Information Technology",
    "Instrumentation Engineering",
    "Mechanical Engineering",
    "Mechatronics Engineering",
    "Oil and Paints Technology",
    "Petro Chemical Engineering",
    "Plastic and Polymer Engineering",
    "Production Engineering",
    "Textile Engineering / Technology",
    "Textile Technology",
    "VLSI"
]

COLLEGE_TYPES = [
    "Government", "Government Autonomous", "Minority", "Un-Aided", "Un-Aided Autonomous", "Unknown"
]

GENDERS = ["General", "Ladies"]

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_colleges(input_data):
    """
    Predict top 5 colleges based on student data

    Args:
        input_data (dict): Student information

    Returns:
        list: Top 5 recommended colleges with confidence scores
    """
    try:
        print(f"DEBUG predict_colleges: input_data = {input_data}")
        # Encode categorical variables
        category_encoded = encoders['category'].transform([input_data['category']])[0]
        gender_encoded = encoders['gender'].transform([input_data['gender']])[0]
        course_encoded = encoders['course_name'].transform([input_data['course_name']])[0]
        college_type_encoded = encoders['college_type'].transform([input_data['college_type']])[0]

        print(f"DEBUG predict_colleges: encodings - cat: {category_encoded}, gen: {gender_encoded}, course: {course_encoded}, college_type: {college_type_encoded}")

        # Create feature DataFrame
        features = pd.DataFrame({
            'rank': [input_data['rank']],
            'percentage': [input_data['percentage']],
            'category_encoded': [category_encoded],
            'gender_encoded': [gender_encoded],
            'course_name_encoded': [course_encoded],
            'college_type_encoded': [college_type_encoded]
        })

        print(f"DEBUG predict_colleges: features = {features}")

        # Get prediction probabilities
        probabilities = model.predict_proba(features)[0]

        print(f"DEBUG predict_colleges: probabilities shape = {probabilities.shape}, first 5 = {probabilities[:5]}")

        # Get top 5 colleges
        top_5_indices = np.argsort(probabilities)[-5:][::-1]
        top_5_probs = probabilities[top_5_indices]

        print(f"DEBUG predict_colleges: top_5_indices = {top_5_indices}, top_5_probs = {top_5_probs}")

        # Decode college names
        recommendations = []
        for idx, prob in zip(top_5_indices, top_5_probs):
            college_name = encoders['college_name'].inverse_transform([idx])[0]
            recommendations.append({
                'rank': len(recommendations) + 1,
                'college_name': college_name,
                'confidence': round(prob * 100, 2)
            })

        print(f"DEBUG predict_colleges: recommendations = {recommendations}")
        return recommendations

    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# VALIDATION FUNCTION
# ============================================================================

VALIDATION_RULES = {
    "rank": {
        "min": 1,
        "max": 100000,
        "type": int,
        "error_message": "Rank must be between 1 and 100000"
    },
    "percentage": {
        "min": 0.0,
        "max": 100.0,
        "type": float,
        "error_message": "Percentage must be between 0 and 100"
    },
    "category": {
        "allowed_values": CATEGORIES,
        "error_message": "Invalid category selected"
    },
    "gender": {
        "allowed_values": ["General", "Ladies"],
        "error_message": "Gender must be either 'General' or 'Ladies'"
    },
    "course_name": {
        "allowed_values": COURSES,
        "error_message": "Invalid course selected"
    },
    "college_type": {
        "allowed_values": COLLEGE_TYPES,
        "error_message": "Invalid college type selected"
    }
}

def validate_input(data):
    """
    Validate user input

    Returns:
        tuple: (is_valid, error_message)
    """
    # Check all required fields present
    required_fields = ["rank", "percentage", "category", "gender", "course_name", "college_type"]
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"

    # Validate and convert rank
    try:
        rank = int(data["rank"])
        if not (VALIDATION_RULES["rank"]["min"] <= rank <= VALIDATION_RULES["rank"]["max"]):
            return False, VALIDATION_RULES["rank"]["error_message"]
    except ValueError:
        return False, "Rank must be a valid number"

    # Validate and convert percentage
    try:
        percentage = float(data["percentage"])
        if not (VALIDATION_RULES["percentage"]["min"] <= percentage <= VALIDATION_RULES["percentage"]["max"]):
            return False, VALIDATION_RULES["percentage"]["error_message"]
    except ValueError:
        return False, "Percentage must be a valid number"

    # Validate category
    if data["category"] not in VALIDATION_RULES["category"]["allowed_values"]:
        return False, VALIDATION_RULES["category"]["error_message"]

    # Validate gender
    if data["gender"] not in VALIDATION_RULES["gender"]["allowed_values"]:
        return False, VALIDATION_RULES["gender"]["error_message"]

    # Validate course_name
    if data["course_name"] not in VALIDATION_RULES["course_name"]["allowed_values"]:
        return False, VALIDATION_RULES["course_name"]["error_message"]

    # Validate college_type
    if data["college_type"] not in VALIDATION_RULES["college_type"]["allowed_values"]:
        return False, VALIDATION_RULES["college_type"]["error_message"]

    return True, "Valid input"

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Landing page with input form"""
    return render_template('index.html', 
                          categories=CATEGORIES,
                          courses=COURSES,
                          college_types=COLLEGE_TYPES,
                          genders=GENDERS)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    print(f"DEBUG predict route: model is None: {model is None}")
    print(f"DEBUG predict route: encoders is None: {encoders is None}")
    if model is None:
        return render_template('index.html',
                             error="Model not loaded. Please contact administrator.",
                             categories=CATEGORIES,
                             courses=COURSES,
                             college_types=COLLEGE_TYPES,
                             genders=GENDERS)
    
    # Get form data
    input_data = {
        'rank': request.form.get('rank'),
        'percentage': request.form.get('percentage'),
        'category': request.form.get('category'),
        'gender': request.form.get('gender'),
        'course_name': request.form.get('course_name'),
        'college_type': request.form.get('college_type')
    }
    
    # Validate input
    is_valid, error_message = validate_input(input_data)
    if not is_valid:
        return render_template('index.html',
                             error=error_message,
                             categories=CATEGORIES,
                             courses=COURSES,
                             college_types=COLLEGE_TYPES,
                             genders=GENDERS,
                             form_data=input_data)
    
    # Convert numeric values
    input_data['rank'] = int(input_data['rank'])
    input_data['percentage'] = float(input_data['percentage'])
    
    # Make prediction
    recommendations = predict_colleges(input_data)
    
    if recommendations is None:
        return render_template('index.html',
                             error="Error making prediction. Please try again.",
                             categories=CATEGORIES,
                             courses=COURSES,
                             college_types=COLLEGE_TYPES,
                             genders=GENDERS,
                             form_data=input_data)
    
    # Store in session for results page
    session['input_data'] = input_data
    session['recommendations'] = recommendations
    
    return redirect(url_for('results'))

@app.route('/results')
def results():
    """Display prediction results"""
    recommendations = session.get('recommendations')
    input_data = session.get('input_data')
    
    if not recommendations or not input_data:
        return redirect(url_for('index'))
    
    return render_template('results.html',
                          recommendations=recommendations,
                          input_data=input_data)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    print(f"DEBUG: model is None: {model is None}")
    print(f"DEBUG: encoders is None: {encoders is None}")
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    try:
        data = request.get_json()
        
        # Validate input
        is_valid, error_message = validate_input(data)
        if not is_valid:
            return jsonify({
                'success': False,
                'error': error_message
            }), 400
        
        # Convert numeric values
        data['rank'] = int(data['rank'])
        data['percentage'] = float(data['percentage'])
        
        # Make prediction
        recommendations = predict_colleges(data)
        
        if recommendations is None:
            return jsonify({
                'success': False,
                'error': 'Prediction failed'
            }), 500
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'input_data': data
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/categories', methods=['GET'])
def api_categories():
    """Get all categories"""
    return jsonify({'categories': CATEGORIES})

@app.route('/api/courses', methods=['GET'])
def api_courses():
    """Get all courses"""
    return jsonify({'courses': COURSES})

@app.route('/api/college-types', methods=['GET'])
def api_college_types():
    """Get all college types"""
    return jsonify({'college_types': COLLEGE_TYPES})

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return render_template('index.html',
                          error="Page not found",
                          categories=CATEGORIES,
                          courses=COURSES,
                          college_types=COLLEGE_TYPES,
                          genders=GENDERS), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('index.html',
                          error="Internal server error. Please try again.",
                          categories=CATEGORIES,
                          courses=COURSES,
                          college_types=COLLEGE_TYPES,
                          genders=GENDERS), 500

# ============================================================================
# RUN APPLICATION
# ============================================================================

if __name__ == '__main__':
    # Check if model file exists
    if not os.path.exists(MODEL_PATH):
        print(f"✗ Error: Model file '{MODEL_PATH}' not found!")
        print("Please place college_recommender_model.pkl in the same directory as app.py")
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)