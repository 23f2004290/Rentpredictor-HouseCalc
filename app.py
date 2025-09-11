from flask import Flask, render_template, request
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load trained models
rent_model = pickle.load(open("rent_model.pkl", "rb"))
buy_model = pickle.load(open("buy_model.pkl", "rb"))

# Mapping dictionaries
furnishing_map = {"unfurnished": 0, "semi": 1, "furnished": 2}
location_map = {"area1": 1, "area2": 2, "area3": 3, "area4": 4, "area5": 5}

# Annual growth rate for rent/price
GROWTH_RATE = 0.05  # 5% per year

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/rent', methods=['GET', 'POST'])
def rent():
    if request.method == 'POST':
        # Get input values
        area = float(request.form['area'])
        rooms = int(request.form['rooms'])
        location = location_map[request.form['location']]
        furnishing = furnishing_map[request.form['furnishing']]
        age = int(request.form['age'])
        after_years = int(request.form['after_years'])

        current_year = 2025
        future_year = current_year + after_years

        # Base prediction using ML
        features = [[area, rooms, location, furnishing, age, current_year]]
        base_rent = rent_model.predict(features)[0]

        # Apply annual growth for future years
        predicted_rent = base_rent * ((1 + GROWTH_RATE) ** after_years)

        # Plot predicted rent over the years
        years = list(range(current_year, future_year + 1))
        rents = []
        for y in years:
            years_diff = y - current_year
            base = rent_model.predict([[area, rooms, location, furnishing, age, y]])[0]
            rents.append(base * ((1 + GROWTH_RATE) ** years_diff))

        # Create plot
        img = io.BytesIO()
        plt.figure(figsize=(6,4))
        plt.plot(years, rents, marker='o', color='green')
        plt.title("Predicted Rent Over Years")
        plt.xlabel("Year")
        plt.ylabel("Rent (₹)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(img, format='png')
        plt.close()
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()

        return render_template('rent.html', rent=round(predicted_rent,2), plot_url=plot_url)
    return render_template('rent.html')

@app.route('/buy', methods=['GET', 'POST'])
def buy():
    if request.method == 'POST':
        # Get input values
        area = float(request.form['area'])
        rooms = int(request.form['rooms'])
        location = location_map[request.form['location']]
        furnishing = furnishing_map[request.form['furnishing']]
        age = int(request.form['age'])
        after_years = int(request.form['after_years'])
        emi_months = int(request.form['emi_months'])

        current_year = 2025
        future_year = current_year + after_years

        # Base prediction using ML
        features = [[area, rooms, location, furnishing, age, current_year]]
        base_price = buy_model.predict(features)[0]

        # Apply annual growth for future years
        predicted_price = base_price * ((1 + GROWTH_RATE) ** after_years)

        # EMI calculation
        emi = predicted_price / emi_months

        # Plot predicted price over the years
        years = list(range(current_year, future_year + 1))
        prices = []
        for y in years:
            years_diff = y - current_year
            base = buy_model.predict([[area, rooms, location, furnishing, age, y]])[0]
            prices.append(base * ((1 + GROWTH_RATE) ** years_diff))

        # Create plot
        img = io.BytesIO()
        plt.figure(figsize=(6,4))
        plt.plot(years, prices, marker='o', color='blue')
        plt.title("Predicted Buy Price Over Years")
        plt.xlabel("Year")
        plt.ylabel("Price (₹)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(img, format='png')
        plt.close()
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()

        return render_template('buy.html', price=round(predicted_price,2), emi=round(emi,2), plot_url=plot_url)
    return render_template('buy.html')

if __name__ == '__main__':
    app.run(debug=True)
