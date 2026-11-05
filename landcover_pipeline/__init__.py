"""
Package entry: per-year land-cover workflow (see year_run.run_year).

Samples come from
https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector
Predictor tables and image tiles come from
1_First_Derivable/Titicaca-new/HLS_Seasonal_Extract_Export.js
"""

from .year_run import run_year

__all__ = ["run_year"]
