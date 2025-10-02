import os
import pandas as pd
import numpy as np
import warnings
import threading
import traceback
import webbrowser
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple, Any
from abc import ABC, abstractmethod

import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from joblib import Parallel, delayed

import tkinter as tk
from tkinter import filedialog, scrolledtext, font, messagebox

# --- CONFIGURATION & INTERNATIONALIZATION (i18n) ---

warnings.simplefilter(action='ignore', category=FutureWarning)

LANGUAGES = {
    'en': {
        'window_title': "Foreign Trade Data Analyzer (Refactored)",
        'language_label': "Language:",
        'data_source_label': "Download data from Comex Stat",
        'folder_config_label': "1. Folder Configuration",
        'export_folder_label': "Export Folder:",
        'import_folder_label': "Import Folder:",
        'output_folder_label': "Output Folder:",
        'browse_button': "Browse...",
        'analysis_params_label': "2. Analysis Parameters",
        'ncm_export_label': "Export NCMs (comma-separated):",
        'ncm_import_label': "Import NCMs (comma-separated):",
        'forecast_horizon_label': "Forecast Horizon (months):",
        'country_select_label': "Country Selection Method:",
        'pareto_radio': "Pareto Analysis",
        'all_countries_radio': "All Countries",
        'pareto_percent_label': "Pareto Percentage (%):",
        'pareto_desc': "The Pareto Principle (80/20 rule) focuses the analysis on the 'vital few'—the countries making up the largest portion of trade value.",
        'execution_label': "3. Execution and Log",
        'start_button': "Start Analysis",
        'processing_button': "Processing...",
        'status_awaiting': "Awaiting start...",
        'error_title': "Error",
        'error_all_folders': "Please select all folders in Step 1.",
        'error_no_ncms': "The Export and Import NCM fields cannot be empty.",
        'warning_title': "Performance Warning",
        'warning_all_countries': "Analyzing 'All Countries' can be extremely time-consuming and memory-intensive.\n\nDo you want to continue?",
        'step1_status': "--- STEP 1: Consolidating data files...",
        'step1_log': "WHAT: Reading all CSV files to create a unified dataset.\nWHY: We need the entire data history in one place for a complete analysis.",
        'consolidating_exports': "Consolidating EXPORT files...",
        'consolidating_imports': "Consolidating IMPORT files...",
        'reading_file': "Reading file",
        'step1_5_status': "--- STEP 1.5: Selecting Countries ({mode})...",
        'step1_5_log_pareto': "WHAT: Applying the Pareto Principle to find the countries that account for {percent}% of the total trade value.\nWHY: To focus the analysis on the most relevant partners, optimizing processing time.",
        'step1_5_log_all': "WHAT: Selecting all unique countries present in the filtered data.\nWHY: For an exhaustive analysis, covering all trade relationships without exclusions.",
        'export_pareto_selected': "Export (Pareto {percent}%): {count} countries selected.",
        'import_pareto_selected': "Import (Pareto {percent}%): {count} countries selected.",
        'export_all_selected': "Export: {count} countries selected.",
        'import_all_selected': "Import: {count} countries selected.",
        'step2_3_status': "--- STEP 2 & 3: Filtering data and preparing time series...",
        'step2_3_log': "WHAT: Filtering data by the selected NCMs and countries, then transforming it into monthly time series.\nWHY: To prepare and organize the data into the chronological format required by forecasting models.",
        'converting_ts': "Converting to time series: {name} ({count} items)...",
        'processed_items': "Processed {processed}/{total}...",
        'ts_completed': "Completed. {count} valid series created.",
        'step4_status': "--- STEP 4: Fitting SARIMA models...",
        'step4_log': "WHAT: Finding the best parameters and fitting a SARIMA model for each time series.\nWHY: To create the mathematical 'intelligence' that will capture trends and seasonality for forecasting.",
        'fitting_models': "Fitting models for: {name} ({count} series)",
        'step5_status': "--- STEP 5: Calculating forecasts...",
        'step5_log': "WHAT: Using the fitted models to predict future values.\nWHY: To generate future forecasts, the main output of the analysis for strategic planning.",
        'calculating_fct_fob': "Calculating forecasts for {count} VL_FOB series...",
        'calculating_fct_kg': "Calculating forecasts for {count} KG_LIQUIDO series...",
        'step6_status': "--- STEP 6: Exporting data to CSV...",
        'step6_log': "WHAT: Saving each generated forecast into an individual, organized CSV file.\nWHY: To store the results so they can be easily accessed and used in other tools.",
        'output_dirs_checked': "Output directories checked/created.",
        'files_saved': "{saved}/{total} files saved...",
        'success_status': "--- PROCESS COMPLETED SUCCESSFULLY! ---",
        'export_finished': "Export finished. {count} CSV files were saved.",
        'critical_error_status': "--- CRITICAL ERROR DURING EXECUTION ---",
        'unexpected_error': "An unexpected error occurred:"
    },
    'pt': {
        'window_title': "Analisador de Dados de Comércio Exterior (Refatorado)",
        'language_label': "Idioma:",
        'data_source_label': "Baixar dados do Comex Stat",
        'folder_config_label': "1. Configuração de Pastas",
        'export_folder_label': "Pasta de Exportação:",
        'import_folder_label': "Pasta de Importação:",
        'output_folder_label': "Pasta de Saída:",
        'browse_button': "Procurar...",
        'analysis_params_label': "2. Parâmetros da Análise",
        'ncm_export_label': "NCMs de Exportação (separados por vírgula):",
        'ncm_import_label': "NCMs de Importação (separados por vírgula):",
        'forecast_horizon_label': "Horizonte de Previsão (meses):",
        'country_select_label': "Método de Seleção de Países:",
        'pareto_radio': "Análise de Pareto",
        'all_countries_radio': "Todos os Países",
        'pareto_percent_label': "Percentual de Pareto (%):",
        'pareto_desc': "O Princípio de Pareto (regra 80/20) foca a análise nos 'poucos vitais' — neste caso, os países que representam a maior parte do valor comercial.",
        'execution_label': "3. Execução e Log",
        'start_button': "Iniciar Análise",
        'processing_button': "Processando...",
        'status_awaiting': "Aguardando início...",
        'error_title': "Erro",
        'error_all_folders': "Por favor, selecione todas as pastas na Etapa 1.",
        'error_no_ncms': "Os campos de NCMs de importação e exportação não podem estar vazios.",
        'warning_title': "Aviso de Desempenho",
        'warning_all_countries': "A análise de 'Todos os Países' pode ser extremamente demorada e consumir muita memória.\n\nDeseja continuar?",
        'step1_status': "--- ETAPA 1: Consolidando arquivos de dados...",
        'step1_log': "O QUE: Lendo todos os arquivos CSV para criar um conjunto de dados unificado.\nPOR QUÊ: Precisamos de todo o histórico de dados em um só lugar para uma análise completa.",
        'consolidating_exports': "Consolidando arquivos de EXPORTAÇÃO...",
        'consolidating_imports': "Consolidando arquivos de IMPORTAÇÃO...",
        'reading_file': "Lendo arquivo",
        'step1_5_status': "--- ETAPA 1.5: Selecionando Países ({mode})...",
        'step1_5_log_pareto': "O QUE: Aplicando o Princípio de Pareto para encontrar os países que representam {percent}% do valor total negociado.\nPOR QUÊ: Focar a análise nos parceiros mais relevantes, otimizando o tempo de processamento.",
        'step1_5_log_all': "O QUE: Selecionando todos os países únicos presentes nos dados filtrados.\nPOR QUÊ: Para uma análise exaustiva, sem exclusões, abrangendo todas as relações comerciais.",
        'export_pareto_selected': "Exportação (Pareto {percent}%): {count} países selecionados.",
        'import_pareto_selected': "Importação (Pareto {percent}%): {count} países selecionados.",
        'export_all_selected': "Exportação: {count} países selecionados.",
        'import_all_selected': "Importação: {count} países selecionados.",
        'step2_3_status': "--- ETAPA 2 & 3: Filtrando dados e preparando séries temporais...",
        'step2_3_log': "O QUE: Filtrando dados pelos NCMs e países selecionados, e transformando-os em séries temporais mensais.\nPOR QUÊ: Preparar e organizar os dados no formato cronológico exigido pelos modelos de previsão.",
        'converting_ts': "Convertendo para séries temporais: {name} ({count} itens)...",
        'processed_items': "Processado {processed}/{total}...",
        'ts_completed': "Concluído. {count} séries válidas criadas.",
        'step4_status': "--- ETAPA 4: Ajustando modelos SARIMA...",
        'step4_log': "O QUE: Buscando os melhores parâmetros e ajustando um modelo SARIMA para cada série temporal.\nPOR QUÊ: Criar a 'inteligência' matemática que capturará tendências e sazonalidades para fazer as previsões.",
        'fitting_models': "Ajustando modelos para: {name} ({count} séries)",
        'step5_status': "--- ETAPA 5: Calculando previsões...",
        'step5_log': "O QUE: Usando os modelos ajustados para prever os valores futuros.\nPOR QUÊ: Gerar as previsões futuras, o principal resultado da análise para o planejamento estratégico.",
        'calculating_fct_fob': "Calculando previsões para {count} séries de VL_FOB...",
        'calculating_fct_kg': "Calculando previsões para {count} séries de KG_LIQUIDO...",
        'step6_status': "--- ETAPA 6: Exportando dados para CSV...",
        'step6_log': "O QUE: Salvando cada previsão gerada em um arquivo CSV individual e organizado.\nPOR QUÊ: Armazenar os resultados para que possam ser facilmente acessados e utilizados em outras ferramentas.",
        'output_dirs_checked': "Diretórios de saída verificados/criados.",
        'files_saved': "{saved}/{total} arquivos salvos...",
        'success_status': "--- PROCESSO CONCLUÍDO COM SUCESSO! ---",
        'export_finished': "Exportação finalizada. {count} arquivos CSV foram salvos.",
        'critical_error_status': "--- ERRO CRÍTICO DURANTE A EXECUÇÃO ---",
        'unexpected_error': "Ocorreu um erro inesperado:"
    },
    'es': {
        'window_title': "Analizador de Datos de Comercio Exterior (Refactorizado)",
        'language_label': "Idioma:",
        'data_source_label': "Descargar datos de Comex Stat",
        'folder_config_label': "1. Configuración de Carpetas",
        'export_folder_label': "Carpeta de Exportación:",
        'import_folder_label': "Carpeta de Importación:",
        'output_folder_label': "Carpeta de Salida:",
        'browse_button': "Buscar...",
        'analysis_params_label': "2. Parámetros del Análisis",
        'ncm_export_label': "NCMs de Exportación (separados por coma):",
        'ncm_import_label': "NCMs de Importación (separados por coma):",
        'forecast_horizon_label': "Horizonte de Pronóstico (meses):",
        'country_select_label': "Método de Selección de Países:",
        'pareto_radio': "Análisis de Pareto",
        'all_countries_radio': "Todos los Países",
        'pareto_percent_label': "Porcentaje de Pareto (%):",
        'pareto_desc': "El Principio de Pareto (regla 80/20) enfoca el análisis en los 'pocos vitales', en este caso, los países que constituyen la mayor parte del valor comercial.",
        'execution_label': "3. Ejecución y Registro",
        'start_button': "Iniciar Análisis",
        'processing_button': "Procesando...",
        'status_awaiting': "Esperando inicio...",
        'error_title': "Error",
        'error_all_folders': "Por favor, seleccione todas las carpetas en el Paso 1.",
        'error_no_ncms': "Los campos de NCM de importación y exportación no pueden estar vacíos.",
        'warning_title': "Advertencia de Rendimiento",
        'warning_all_countries': "Analizar 'Todos los Países' puede consumir mucho tiempo y memoria, dependiendo del tamaño de los datos.\n\n¿Desea continuar?",
        'step1_status': "--- PASO 1: Consolidando archivos de datos...",
        'step1_log': "QUÉ: Leyendo todos los archivos CSV para crear un conjunto de datos unificado.\nPOR QUÉ: Necesitamos todo el historial de datos en un solo lugar para un análisis completo.",
        'consolidating_exports': "Consolidando archivos de EXPORTACIÓN...",
        'consolidating_imports': "Consolidando archivos de IMPORTACIÓN...",
        'reading_file': "Leyendo archivo",
        'step1_5_status': "--- PASO 1.5: Seleccionando Países ({mode})...",
        'step1_5_log_pareto': "QUÉ: Aplicando el Principio de Pareto para encontrar los países que representan el {percent}% del valor total negociado.\nPOR QUÉ: Para enfocar el análisis en los socios más relevantes, optimizando el tiempo de procesamiento.",
        'step1_5_log_all': "QUÉ: Seleccionando todos los países únicos presentes en los datos filtrados.\nPOR QUÉ: Para un análisis exhaustivo, sin exclusiones, que abarque todas las relaciones comerciales.",
        'export_pareto_selected': "Exportación (Pareto {percent}%): {count} países seleccionados.",
        'import_pareto_selected': "Importación (Pareto {percent}%): {count} países seleccionados.",
        'export_all_selected': "Exportación: {count} países seleccionados.",
        'import_all_selected': "Importación: {count} países seleccionados.",
        'step2_3_status': "--- PASO 2 & 3: Filtrando datos y preparando series temporales...",
        'step2_3_log': "QUÉ: Filtrando datos por los NCMs y países seleccionados, y transformándolos en series de tiempo mensuales.\nPOR QUÉ: Para preparar y organizar los datos en el formato cronológico requerido por los modelos de pronóstico.",
        'converting_ts': "Convirtiendo a series temporales: {name} ({count} ítems)...",
        'processed_items': "Procesado {processed}/{total}...",
        'ts_completed': "Completado. {count} series válidas creadas.",
        'step4_status': "--- PASO 4: Ajustando modelos SARIMA...",
        'step4_log': "QUÉ: Buscando los mejores parámetros y ajustando un modelo SARIMA para cada serie temporal.\nPOR QUÉ: Para crear la 'inteligencia' matemática que capturará tendencias y estacionalidades para hacer los pronósticos.",
        'fitting_models': "Ajustando modelos para: {name} ({count} series)",
        'step5_status': "--- PASO 5: Calculando pronósticos...",
        'step5_log': "QUÉ: Usando los modelos ajustados para predecir los valores futuros.\nPOR QUÉ: Para generar los pronósticos futuros, el principal resultado del análisis para la planificación estratégica.",
        'calculating_fct_fob': "Calculando pronósticos para {count} series de VL_FOB...",
        'calculating_fct_kg': "Calculando pronósticos para {count} series de KG_LIQUIDO...",
        'step6_status': "--- PASO 6: Exportando datos a CSV...",
        'step6_log': "QUÉ: Guardando cada pronóstico generado en un archivo CSV individual y organizado.\nPOR QUÉ: Para almacenar los resultados de forma que puedan ser fácilmente accedidos y utilizados en otras herramientas.",
        'output_dirs_checked': "Directorios de salida verificados/creados.",
        'files_saved': "{saved}/{total} archivos guardados...",
        'success_status': "--- ¡PROCESO COMPLETADO CON ÉXITO! ---",
        'export_finished': "Exportación finalizada. Se guardaron {count} archivos CSV.",
        'critical_error_status': "--- ERROR CRÍTICO DURANTE LA EJECUCIÓN ---",
        'unexpected_error': "Ocurrió un error inesperado:"
    }
}


@dataclass
class AnalysisConfig:
    """A dataclass to hold all configuration parameters for the analysis."""
    export_path: str
    import_path: str
    output_path: str
    ncm_export: List[str]
    ncm_import: List[str]
    country_mode: str
    pareto_percent: float
    lang_code: str
    forecast_steps: int


# --- ABSTRACT INTERFACES (ISP / DIP) ---

class Logger(ABC):
    """An abstract interface for logging, decoupling the backend from the UI."""

    @abstractmethod
    def set_status(self, message: str):
        pass

    @abstractmethod
    def log(self, message: str):
        pass

    @abstractmethod
    def get_text(self, key: str, **kwargs) -> str:
        pass


# --- CORE BUSINESS LOGIC CLASSES (SRP) ---

class DataManager:
    """Handles loading and consolidating data from CSV files."""

    def __init__(self, config: AnalysisConfig, logger: Logger):
        self._config = config
        self._logger = logger
        self._column_types = {'CO_ANO': str, 'CO_MES': str, 'CO_NCM': str, 'CO_PAIS': str, 'SG_UF_NCM': str,
                              'CO_VIA': str, 'KG_LIQUIDO': float, 'VL_FOB': float}

    def load(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads and consolidates both export and import data."""
        export_df = self._consolidate('export')
        import_df = self._consolidate('import')
        return export_df, import_df

    def _consolidate(self, flow_type: str) -> pd.DataFrame:
        path = self._config.export_path if flow_type == 'export' else self._config.import_path
        log_key = 'consolidating_exports' if flow_type == 'export' else 'consolidating_imports'
        self._logger.log(self._logger.get_text(log_key) + "\n")

        df = pd.DataFrame()
        file_list = [f for f in os.listdir(path) if f.endswith('.csv')]
        for i, filename in enumerate(file_list):
            self._logger.log(f"  - {self._logger.get_text('reading_file')} {i + 1}/{len(file_list)}: {filename}\n")
            temp_df = pd.read_csv(os.path.join(path, filename), sep=';', dtype=self._column_types, on_bad_lines='skip')
            df = pd.concat([df, temp_df], ignore_index=True)
        return df


class DataFilter:
    """Handles all data filtering and selection logic."""

    def select_countries(self, df: pd.DataFrame, mode: str, pareto_percent: float) -> List[str]:
        if mode == 'All':
            return df['CO_PAIS'].unique().tolist()

        pareto_value = pareto_percent / 100.0
        fob_per_country = df.groupby('CO_PAIS')['VL_FOB'].sum().sort_values(ascending=False)
        pareto_cumsum = fob_per_country.cumsum() / fob_per_country.sum()
        return pareto_cumsum[pareto_cumsum <= pareto_value].index.tolist()

    def filter_final_dataset(self, df: pd.DataFrame, ncms: List[str], countries: List[str]) -> pd.DataFrame:
        return df[(df['CO_NCM'].isin(ncms)) & (df['CO_PAIS'].isin(countries)) & (df['CO_VIA'] == '01')]


class TimeSeriesProcessor:
    """Handles transformation of tabular data into time series."""

    def create_all_series(self, df: pd.DataFrame, ncm_list: List[str]) -> Dict[str, Dict]:
        ncm_uf_dict = self._group_by(df, ncm_list, ['CO_NCM', 'SG_UF_NCM'])
        ncm_uf_country_dict = self._group_by(df, ncm_list, ['CO_NCM', 'SG_UF_NCM', 'CO_PAIS'])

        ts_ncm_uf = {key: self._to_monthly_series(data) for key, data in ncm_uf_dict.items() if not data.empty}
        ts_ncm_uf_country = {key: self._to_monthly_series(data) for key, data in ncm_uf_country_dict.items() if
                             not data.empty}

        return {"NCM/UF": ts_ncm_uf, "NCM/UF/Country": ts_ncm_uf_country}

    def _group_by(self, df: pd.DataFrame, ncms: List[str], keys: List[str]) -> Dict[Tuple, pd.DataFrame]:
        grouped_data = {}
        unique_combinations = df[keys].drop_duplicates().to_records(index=False)
        for combo in unique_combinations:
            if combo[0] not in ncms: continue

            query = ' & '.join([f'`{col}` == "{val}"' for col, val in zip(keys, combo)])
            grouped_data[tuple(combo)] = df.query(query)
        return grouped_data

    def _to_monthly_series(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        if df is None or df.empty: return None
        ts_df = df.copy()
        ts_df['DATE'] = pd.to_datetime(ts_df['CO_ANO'].astype(str) + ts_df['CO_MES'].astype(str).str.zfill(2),
                                       format='%Y%m')
        ts_df.set_index('DATE', inplace=True)
        ts_df = ts_df.groupby(pd.Grouper(freq='MS'))[['KG_LIQUIDO', 'VL_FOB']].sum()
        return ts_df.asfreq('MS', fill_value=0)


class SarimaModelTrainer:
    """Handles fitting of SARIMA models."""

    def fit_models_in_parallel(self, ts_dict: Dict[Tuple, pd.DataFrame]) -> Dict[Tuple, Any]:
        results = Parallel(n_jobs=-1)(delayed(self._fit_one)(key, ts) for key, ts in ts_dict.items())
        models = {}
        for key, fob_model, kg_model in results:
            if fob_model: models[(key, "fob")] = fob_model
            if kg_model: models[(key, "kg")] = kg_model
        return models

    def _fit_one(self, key: Tuple, df: pd.DataFrame) -> Tuple:
        if df is None or df.empty or len(df) < 24: return key, None, None
        try:
            monthly_data = df.resample('M').sum()
            fob_model, kg_model = None, None
            if monthly_data['VL_FOB'].nunique() > 1:
                fob_model = self._find_and_fit(monthly_data['VL_FOB'])
            if monthly_data['KG_LIQUIDO'].nunique() > 1:
                kg_model = self._find_and_fit(monthly_data['KG_LIQUIDO'])
            return key, fob_model, kg_model
        except Exception:
            return key, None, None

    def _find_and_fit(self, series: pd.Series) -> Any:
        auto_model = pm.auto_arima(series, m=12, seasonal=True, suppress_warnings=True, error_action='ignore',
                                   stepwise=True, trace=False)
        model = SARIMAX(series, order=auto_model.order, seasonal_order=auto_model.seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False)


class Forecaster:
    """Handles generation of forecasts from fitted models."""

    def generate_forecasts(self, models: Dict[Tuple, Any], steps: int, group_name: str) -> Dict[str, np.ndarray]:
        forecasts = {}
        for (key_tuple, var_type), model in models.items():
            try:
                forecast_values = model.get_forecast(steps=steps).predicted_mean.values
                key_str = '_'.join(map(str, key_tuple))
                var_name = "VL_FOB" if var_type == "fob" else "KG_LIQUIDO"
                forecast_key = f"FCT_{var_name}_{group_name}_{key_str}"
                forecasts[forecast_key] = forecast_values
            except Exception:
                continue
        return forecasts


class ResultsExporter:
    """Handles saving results to CSV files."""

    def __init__(self, output_path: str):
        self._base_path = output_path
        self._path_map = {}

    def export(self, forecasts: Dict[str, np.ndarray], flow: str):
        self._setup_directories(flow)
        total_files = len(forecasts)
        saved_count = 0
        for key, data in forecasts.items():
            is_country_specific = "Country" in key
            folder_key = f"{flow.upper()}_COUNTRY" if is_country_specific else f"{flow.upper()}_NCM_UF"
            folder_path = self._path_map.get(folder_key)
            if not folder_path: continue

            file_path = os.path.join(folder_path, f'{key}_{flow.upper()}.csv')
            np.savetxt(file_path, data, delimiter=',', fmt='%.6f')
            saved_count += 1
        return saved_count, total_files

    def _setup_directories(self, flow: str):
        flow_upper = flow.upper()
        self._path_map[f"{flow_upper}_NCM_UF"] = os.path.join(self._base_path, f"{flow}_ncm_uf")
        self._path_map[f"{flow_upper}_COUNTRY"] = os.path.join(self._base_path, f"{flow}_ncm_uf_country")
        for path in self._path_map.values():
            os.makedirs(path, exist_ok=True)


# --- ORCHESTRATION CLASS ---

class AnalysisPipeline:
    """Orchestrates the entire analysis workflow."""

    def __init__(self, config: AnalysisConfig, logger: Logger):
        self.config = config
        self.logger = logger
        self.data_manager = DataManager(config, logger)
        self.filterer = DataFilter()
        self.ts_processor = TimeSeriesProcessor()
        self.model_trainer = SarimaModelTrainer()
        self.forecaster = Forecaster()
        self.exporter = ResultsExporter(config.output_path)

    def run(self):
        try:
            self.logger.set_status(self.logger.get_text('step1_status'))
            self.logger.log(self.logger.get_text('step1_log') + "\n" + "-" * 50 + "\n")
            export_df, import_df = self.data_manager.load()

            total_saved, total_forecasts = 0, 0

            saved, forecasts_count = self._process_flow("export", export_df, self.config.ncm_export)
            total_saved += saved
            total_forecasts += forecasts_count

            saved, forecasts_count = self._process_flow("import", import_df, self.config.ncm_import)
            total_saved += saved
            total_forecasts += forecasts_count

            self.logger.set_status(self.logger.get_text('success_status'))
            self.logger.log(f"\n{self.logger.get_text('export_finished', count=total_saved)}\n")
        except Exception as e:
            self.logger.set_status(self.logger.get_text('critical_error_status'))
            self.logger.log(f"\n{self.logger.get_text('unexpected_error')}\n{e}\n\n{traceback.format_exc()}")

    def _process_flow(self, flow_type: str, df: pd.DataFrame, ncm_list: List[str]) -> Tuple[int, int]:
        self.logger.set_status(self.logger.get_text('step1_5_status', mode=self.config.country_mode))
        selected_countries = self.filterer.select_countries(df, self.config.country_mode, self.config.pareto_percent)
        final_df = self.filterer.filter_final_dataset(df, ncm_list, selected_countries)

        self.logger.set_status(self.logger.get_text('step2_3_status'))
        ts_groups = self.ts_processor.create_all_series(final_df, ncm_list)

        all_forecasts = {}
        for group_name, ts_data in ts_groups.items():
            if not ts_data: continue

            self.logger.set_status(self.logger.get_text('step4_status'))
            models = self.model_trainer.fit_models_in_parallel(ts_data)

            self.logger.set_status(self.logger.get_text('step5_status'))
            forecasts = self.forecaster.generate_forecasts(models, self.config.forecast_steps,
                                                           group_name.replace("/", "_"))
            all_forecasts.update(forecasts)

        self.logger.set_status(self.logger.get_text('step6_status'))
        saved, total = self.exporter.export(all_forecasts, flow_type)
        return saved, total


# --- GUI IMPLEMENTATION ---

class GuiLogger(Logger):
    """A concrete Logger that sends messages to the Tkinter GUI."""

    def __init__(self, app_instance: 'App'):
        self._app = app_instance
        self._lang = app_instance.lang_var.get()

    def set_status(self, message: str):
        self._app.update_status_label(message)

    def log(self, message: str):
        self._app.log_message(message)

    def get_text(self, key: str, **kwargs) -> str:
        return LANGUAGES[self._lang].get(key, f"<{key}>").format(**kwargs)


class App:
    """The main application class for the GUI. SRP: Manages UI and user events ONLY."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.geometry("900x750")
        self._create_widgets()
        self.change_language()

    def _create_widgets(self):
        main_frame = tk.Frame(self.root, padx=10, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self._create_top_bar(main_frame)
        self._create_path_frame(main_frame)
        self._create_params_frame(main_frame)
        self._create_control_frame(main_frame)

    def _create_top_bar(self, parent):
        top_frame = tk.Frame(parent)
        top_frame.pack(fill=tk.X, expand=False, pady=(0, 10))
        lang_frame = tk.Frame(top_frame)
        lang_frame.pack(side=tk.LEFT)
        self.lang_label = tk.Label(lang_frame)
        self.lang_label.pack(side=tk.LEFT, padx=(0, 5))
        self.lang_var = tk.StringVar(value="en")
        tk.Radiobutton(lang_frame, text="English", variable=self.lang_var, value="en",
                       command=self.change_language).pack(side=tk.LEFT)
        tk.Radiobutton(lang_frame, text="Português", variable=self.lang_var, value="pt",
                       command=self.change_language).pack(side=tk.LEFT)
        tk.Radiobutton(lang_frame, text="Español", variable=self.lang_var, value="es",
                       command=self.change_language).pack(side=tk.LEFT)
        link_font = font.Font(family="Helvetica", size=9, underline=True)
        self.link_label = tk.Label(top_frame, fg="blue", cursor="hand2", font=link_font)
        self.link_label.pack(side=tk.RIGHT)
        self.link_label.bind("<Button-1>", lambda e: webbrowser.open_new(
            "https://www.gov.br/mdic/pt-br/assuntos/comercio-exterior/estatisticas/base-de-dados-bruta"))

    def _create_path_frame(self, parent):
        self.path_frame = tk.LabelFrame(parent, padx=10, pady=10)
        self.path_frame.pack(fill=tk.X, expand=False, pady=5)
        self.path_frame.columnconfigure(1, weight=1)
        self.export_folder_label = tk.Label(self.path_frame)
        self.export_folder_label.grid(row=0, column=0, sticky="w", pady=2)
        self.export_path = tk.StringVar()
        tk.Entry(self.path_frame, textvariable=self.export_path).grid(row=0, column=1, sticky="we", padx=5)
        self.export_browse_btn = tk.Button(self.path_frame, command=lambda: self.browse_folder(self.export_path))
        self.export_browse_btn.grid(row=0, column=2)
        self.import_folder_label = tk.Label(self.path_frame)
        self.import_folder_label.grid(row=1, column=0, sticky="w", pady=2)
        self.import_path = tk.StringVar()
        tk.Entry(self.path_frame, textvariable=self.import_path).grid(row=1, column=1, sticky="we", padx=5)
        self.import_browse_btn = tk.Button(self.path_frame, command=lambda: self.browse_folder(self.import_path))
        self.import_browse_btn.grid(row=1, column=2)
        self.output_folder_label = tk.Label(self.path_frame)
        self.output_folder_label.grid(row=2, column=0, sticky="w", pady=2)
        self.output_path = tk.StringVar()
        tk.Entry(self.path_frame, textvariable=self.output_path).grid(row=2, column=1, sticky="we", padx=5)
        self.output_browse_btn = tk.Button(self.path_frame, command=lambda: self.browse_folder(self.output_path))
        self.output_browse_btn.grid(row=2, column=2)

    def _create_params_frame(self, parent):
        self.params_frame = tk.LabelFrame(parent, padx=10, pady=10)
        self.params_frame.pack(fill=tk.X, expand=False, pady=5)
        self.params_frame.columnconfigure(1, weight=1)

        self.ncm_export_label = tk.Label(self.params_frame)
        self.ncm_export_label.grid(row=0, column=0, sticky="w", pady=2)
        self.ncm_export_var = tk.StringVar(value="12019000, 26011100, 10059010, 17011400, 2023000")
        tk.Entry(self.params_frame, textvariable=self.ncm_export_var).grid(row=0, column=1, columnspan=2, sticky="we",
                                                                           padx=5)

        self.ncm_import_label = tk.Label(self.params_frame)
        self.ncm_import_label.grid(row=1, column=0, sticky="w", pady=2)
        self.ncm_import_var = tk.StringVar(value="31054000, 27101922, 27090010")
        tk.Entry(self.params_frame, textvariable=self.ncm_import_var).grid(row=1, column=1, columnspan=2, sticky="we",
                                                                           padx=5)

        self.forecast_horizon_label = tk.Label(self.params_frame)
        self.forecast_horizon_label.grid(row=2, column=0, sticky="w", pady=(10, 2))
        self.forecast_steps_var = tk.IntVar(value=24)
        horizon_frame = tk.Frame(self.params_frame)
        horizon_frame.grid(row=2, column=1, columnspan=2, sticky="w", padx=5)
        for months in [12, 24, 36, 48, 60, 120]:
            tk.Radiobutton(horizon_frame, text=str(months), variable=self.forecast_steps_var, value=months).pack(
                side=tk.LEFT)

        self.country_select_label = tk.Label(self.params_frame)
        self.country_select_label.grid(row=3, column=0, sticky="w", pady=(10, 2))
        self.country_mode = tk.StringVar(value="Pareto")
        self.pareto_radio = tk.Radiobutton(self.params_frame, variable=self.country_mode, value="Pareto",
                                           command=self.toggle_pareto_options)
        self.pareto_radio.grid(row=4, column=0, sticky="w")
        self.all_countries_radio = tk.Radiobutton(self.params_frame, variable=self.country_mode, value="All",
                                                  command=self.toggle_pareto_options)
        self.all_countries_radio.grid(row=5, column=0, sticky="w")

        self.pareto_frame = tk.Frame(self.params_frame)
        self.pareto_frame.grid(row=4, column=1, rowspan=2, columnspan=2, sticky="we", padx=5)
        self.pareto_percent_label = tk.Label(self.pareto_frame)
        self.pareto_percent_label.pack(side=tk.LEFT)
        self.pareto_percent_var = tk.DoubleVar(value=80.0)
        tk.Entry(self.pareto_frame, textvariable=self.pareto_percent_var, width=5).pack(side=tk.LEFT, padx=5)
        self.pareto_desc_label = tk.Label(self.pareto_frame, wraplength=350, justify=tk.LEFT, fg="gray")
        self.pareto_desc_label.pack(side=tk.LEFT, padx=10)

    def _create_control_frame(self, parent):
        self.control_frame = tk.LabelFrame(parent, padx=10, pady=10)
        self.control_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.start_button = tk.Button(self.control_frame, bg="#2E8B57", fg="white", font=("Helvetica", 10, "bold"),
                                      command=self.start_analysis_thread)
        self.start_button.pack(pady=5)
        status_font = font.Font(family="Helvetica", size=10, weight="bold")
        self.status_label = tk.Label(self.control_frame, fg="#000080", font=status_font, anchor="w")
        self.status_label.pack(fill=tk.X, pady=(5, 0))
        self.log_text = scrolledtext.ScrolledText(self.control_frame, wrap=tk.WORD, state='disabled',
                                                  font=("Courier New", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

    def change_language(self):
        lang = self.lang_var.get()
        self.root.title(LANGUAGES[lang]['window_title'])
        self.lang_label.config(text=LANGUAGES[lang]['language_label'])
        self.link_label.config(text=LANGUAGES[lang]['data_source_label'])
        self.path_frame.config(text=LANGUAGES[lang]['folder_config_label'])
        self.export_folder_label.config(text=LANGUAGES[lang]['export_folder_label'])
        self.import_folder_label.config(text=LANGUAGES[lang]['import_folder_label'])
        self.output_folder_label.config(text=LANGUAGES[lang]['output_folder_label'])
        self.export_browse_btn.config(text=LANGUAGES[lang]['browse_button'])
        self.import_browse_btn.config(text=LANGUAGES[lang]['browse_button'])
        self.output_browse_btn.config(text=LANGUAGES[lang]['browse_button'])
        self.params_frame.config(text=LANGUAGES[lang]['analysis_params_label'])
        self.ncm_export_label.config(text=LANGUAGES[lang]['ncm_export_label'])
        self.ncm_import_label.config(text=LANGUAGES[lang]['ncm_import_label'])
        self.forecast_horizon_label.config(text=LANGUAGES[lang]['forecast_horizon_label'])
        self.country_select_label.config(text=LANGUAGES[lang]['country_select_label'])
        self.pareto_radio.config(text=LANGUAGES[lang]['pareto_radio'])
        self.all_countries_radio.config(text=LANGUAGES[lang]['all_countries_radio'])
        self.pareto_percent_label.config(text=LANGUAGES[lang]['pareto_percent_label'])
        self.pareto_desc_label.config(text=LANGUAGES[lang]['pareto_desc'])
        self.control_frame.config(text=LANGUAGES[lang]['execution_label'])
        self.start_button.config(text=LANGUAGES[lang]['start_button'])
        self.status_label.config(text=LANGUAGES[lang]['status_awaiting'])
        self.toggle_pareto_options()

    def start_analysis_thread(self):
        lang = self.lang_var.get()
        if not all([self.export_path.get(), self.import_path.get(), self.output_path.get()]):
            messagebox.showerror(LANGUAGES[lang]['error_title'], LANGUAGES[lang]['error_all_folders'])
            return

        config = AnalysisConfig(
            export_path=self.export_path.get(),
            import_path=self.import_path.get(),
            output_path=self.output_path.get(),
            ncm_export=[ncm.strip() for ncm in self.ncm_export_var.get().split(',') if ncm.strip()],
            ncm_import=[ncm.strip() for ncm in self.ncm_import_var.get().split(',') if ncm.strip()],
            country_mode=self.country_mode.get(),
            pareto_percent=self.pareto_percent_var.get(),
            lang_code=lang,
            forecast_steps=self.forecast_steps_var.get()
        )

        if config.country_mode == 'All':
            if not messagebox.askokcancel(LANGUAGES[lang]['warning_title'], LANGUAGES[lang]['warning_all_countries']):
                return

        logger = GuiLogger(self)
        pipeline = AnalysisPipeline(config, logger)

        self.start_button.config(state="disabled", text=LANGUAGES[lang]['processing_button'])
        thread = threading.Thread(target=pipeline.run, daemon=True)
        thread.start()
        self._check_thread(thread)

    def _check_thread(self, thread: threading.Thread):
        if thread.is_alive():
            self.root.after(100, lambda: self._check_thread(thread))
        else:
            lang = self.lang_var.get()
            self.start_button.config(state="normal", text=LANGUAGES[lang]['start_button'])

    def browse_folder(self, path_var):
        folder_selected = filedialog.askdirectory()
        if folder_selected: path_var.set(folder_selected)

    def toggle_pareto_options(self):
        if self.country_mode.get() == "Pareto":
            self.pareto_frame.grid(row=4, column=1, rowspan=2, columnspan=2, sticky="we", padx=5)
        else:
            self.pareto_frame.grid_remove()

    def update_status_label(self, message: str):
        self.status_label.config(text=message)
        self.log_text.configure(state='normal')
        self.log_text.delete(1.0, tk.END)
        self.log_text.configure(state='disabled')
        self.root.update_idletasks()

    def log_message(self, message: str):
        self.log_text.configure(state='normal')
        self.log_text.insert(tk.END, message)
        self.log_text.configure(state='disabled')
        self.log_text.see(tk.END)
        self.root.update_idletasks()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()