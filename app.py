from flask import Flask, render_template, request, flash, redirect
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import timedelta

app = Flask(__name__)
app.secret_key = 'weather_secret'

# === НАСТРОЙКИ ===
sns.set_style("darkgrid")
plt.rcParams['figure.facecolor'] = '#212529'
plt.rcParams['axes.facecolor'] = '#212529'
plt.rcParams['text.color'] = 'white'
plt.rcParams['axes.labelcolor'] = 'white'
plt.rcParams['xtick.color'] = 'white'
plt.rcParams['ytick.color'] = 'white'

FORECAST_HORIZON = 6  # 6 часов вперёд

# === ЗАГРУЗКА МОДЕЛЕЙ ===
print("Загружаем модели...")
MODELS = {}
variables = ['temperature','humidity','pressure','wind_u','wind_v','precipitation']

for var in variables:
    MODELS[var] = joblib.load(f'arima_model_{var}_test.pkl')

# Попытка загрузить классификатор дождя
try:
    MODELS['rain_clf'] = joblib.load('rain_classifier.pkl')
    print("Классификатор дождя успешно загружен")
    RAIN_CLASSIFIER_OK = True
except Exception as e:
    print("ВНИМАНИЕ: rain_classifier.pkl не найден → осадки будут без коррекции")
    MODELS['rain_clf'] = None
    RAIN_CLASSIFIER_OK = False

print("Все модели загружены!\n")

def plot_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor='#212529')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Файл не выбран!', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            flash('Пожалуйста, загрузите CSV-файл', 'danger')
            return redirect(request.url)

        try:
            df = pd.read_csv(file, parse_dates=['timestamp'])
            df.set_index('timestamp', inplace=True)

            required = ['temperature','precipitation','humidity','wind_speed','wind_direction','pressure']
            if not all(col in df.columns for col in required):
                flash(f'Недостаточно данных. Нужно: {required}', 'danger')
                return redirect(request.url)

            # Преобработка
            df['wind_u'] = df['wind_speed'] * np.cos(np.deg2rad(df['wind_direction']))
            df['wind_v'] = df['wind_speed'] * np.sin(np.deg2rad(df['wind_direction']))
            df = df.drop(['wind_direction','wind_speed'], axis=1)
            df = df.resample('H').mean().interpolate()
            df = df.iloc[-24:]

            # Восстанавливаем скорость и направление ветра для графиков
            df['wind_speed'] = np.sqrt(df['wind_u']**2 + df['wind_v']**2)
            df['wind_direction'] = np.rad2deg(np.arctan2(df['wind_v'], df['wind_u'])) % 360

            # === ПРОГНОЗ ===
            forecast = {}
            for var in ['temperature','humidity','pressure','wind_u','wind_v','precipitation']:
                f = MODELS[var].forecast(steps=FORECAST_HORIZON)
                forecast[var] = f.values

            # === КОРРЕКЦИЯ ОСАДКОВ ===
            if RAIN_CLASSIFIER_OK and MODELS['rain_clf'] is not None:
                X = df[['temperature','humidity','pressure']].iloc[-FORECAST_HORIZON:]
                prob_rain = MODELS['rain_clf'].predict_proba(X)[:,1]
                rain_forecast = (prob_rain > 0.5).astype(int)
                precip_adj = forecast['precipitation'].copy()
                precip_adj[rain_forecast == 0] = 0.0
            else:
                prob_rain = np.full(FORECAST_HORIZON, 0.5)
                precip_adj = forecast['precipitation'].copy()

            forecast['precipitation_adj'] = precip_adj
            forecast['rain_prob'] = prob_rain

            # Ветер
            forecast['wind_speed'] = np.sqrt(forecast['wind_u']**2 + forecast['wind_v']**2)
            forecast['wind_direction'] = np.rad2deg(np.arctan2(forecast['wind_v'], forecast['wind_u'])) % 360

            # DataFrame с прогнозом
            last_time = df.index[-1]
            forecast_idx = pd.date_range(last_time + timedelta(hours=1), periods=FORECAST_HORIZON, freq='H')
            forecast_df = pd.DataFrame(forecast, index=forecast_idx).round(2)

            # === ГРАФИКИ ВХОДНЫХ ДАННЫХ (24 часа) ===
            input_plots = []

            # Считаем скорость и направление ветра из u/v
            df['wind_speed'] = np.sqrt(df['wind_u']**2 + df['wind_v']**2)
            df['wind_direction'] = np.rad2deg(np.arctan2(df['wind_v'], df['wind_u'])) % 360

            vars_plot = [
                ('temperature', 'Температура, °C', 'cyan'),
                ('humidity', 'Влажность, %', 'lightgreen'),
                ('pressure', 'Давление, гПа', 'orange'),
                ('wind_speed', 'Скорость ветра, м/с', 'yellow'),
                ('wind_direction', 'Направление ветра, °', 'pink'),
                ('precipitation', 'Осадки, мм/ч', 'lightblue'),
            ]

            for var, title, color in vars_plot:
                fig, ax = plt.subplots(figsize=(10,4))
                ax.plot(df.index, df[var], color=color, linewidth=2, marker='o', markersize=4)
                ax.set_title(title, fontsize=14, color='white')
                ax.grid(True, alpha=0.3)
                input_plots.append(plot_to_base64(fig))
                plt.close(fig)

            # === ГРАФИКИ ПРОГНОЗА (последние 12 ч + прогноз) ===
            forecast_plots = []
            colors = ['cyan','lightgreen','orange','yellow','pink','lightblue']
            vars_forecast = [
                ('temperature', 'Температура'),
                ('humidity', 'Влажность'),
                ('pressure', 'Давление'),
                ('wind_speed', 'Скорость ветра'),
                ('wind_direction', 'Направление ветра'),
                ('precipitation_adj', 'Осадки (с коррекцией)'),
            ]

            for i, (var, title) in enumerate(vars_forecast):
                fig, ax = plt.subplots(figsize=(10,4))
    
                # Последние 12 часов — берём из df, но если это precipitation_adj — берём из forecast_df
                if var == 'precipitation_adj':
                    # Для осадков с коррекцией показываем только прогноз (входных нет)
                    ax.plot(forecast_df.index, forecast_df[var], label='Прогноз 6 ч', color=colors[i], linewidth=3, marker='D', markersize=8)
                else:
                    # Для всех остальных — последние 12 часов + прогноз
                    ax.plot(df.index[-12:], df[var].iloc[-12:], label='Ввод (12 ч)', color='white', alpha=0.7, linewidth=2)
                    ax.plot(forecast_df.index, forecast_df[var], label='Прогноз 6 ч', color=colors[i], linewidth=3, marker='D', markersize=8)
    
                ax.set_title(title, fontsize=14, color='white', fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                forecast_plots.append(plot_to_base64(fig))
                plt.close(fig)

            # === ВЕРОЯТНОСТЬ ДОЖДЯ ===
            fig, ax = plt.subplots(figsize=(10,5))
            ax.plot(forecast_df.index, forecast_df['rain_prob']*100, color='lime', linewidth=4, marker='o')
            ax.fill_between(forecast_df.index, 0, forecast_df['rain_prob']*100, alpha=0.3, color='lime')
            ax.set_ylim(0,100)
            ax.set_title('Вероятность дождя (%)', fontsize=16, color='white')
            ax.grid(True, alpha=0.3)
            rain_plot = plot_to_base64(fig)
            plt.close(fig)

            return render_template('index.html',
                                   input_plots=input_plots,
                                   forecast_plots=forecast_plots,
                                   rain_plot=rain_plot,
                                   forecast_table=forecast_df.to_html(classes='table table-dark table-striped', border=0),
                                   success=True)

        except Exception as e:
            flash(f'Ошибка: {str(e)}', 'danger')

    return render_template('index.html', success=False)

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5001)
