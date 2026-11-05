// =====================================================================================
// PROJECT TRANSCEND — HLS SEASONAL EXTRACT AND EXPORT
// =====================================================================================
// Extraction step of an automated Random Forest land-cover pipeline.
//
// 1. Samples
//    Collect the points in
//    https://ee-christhianscunha.projects.earthengine.app/view/transcend-samplecollector
//    Export the points as an Earth Engine asset (Tasks tab). Copy that asset
//    path into `cropPoints` below, replacing the example path.
//
// 2. This script
//    Reads that asset and extracts the same 24 predictors used by the local pipeline:
//      - HLS_Points_{year}.csv          predictor values at each sample point
//      - HLS_Image_{year}_Tile_{n}.tif  the same predictors, tiled over the basin
//    Run the tasks from the Tasks tab and download the Transcend folder from Drive.
//
// 3. Classification
//    Copy the CSV files and the GeoTIFFs into
//    1_First_Derivable/Titicaca-new/asset/
//    then, from Monitoring Toolbox/landcover_pipeline/, run:
//      python run_landcover_by_year.py --year 2024
//    That package trains the Random Forest on the CSV and classifies the tiles.
//    Outputs land in Monitoring Toolbox/outputs/results/{year}/.
//
// Season: 1 Oct of `year` through 1 Oct of `year` + 1 (12 months).
// Years queued below: 2015–2024.
// In Earth Engine, NASA/HLS/HLSL30/v002 optical bands are already surface
// reflectance (0–1). Do not multiply by 0.0001; that factor applies only to
// the original int16 files distributed by NASA.
// =====================================================================================

// -------------------------------------------------------------------------------------
// 1. Region of interest and training points
// -------------------------------------------------------------------------------------
var roi = ee.FeatureCollection("projects/ee-christhianscunha/assets/transcend/TDP_map");

// Asset path exported from the Sample Collector. Replace it before running.
var cropPoints = ee.FeatureCollection("projects/ee-christhianscunha/assets/transcend/Training_Samples_Manual_V6")
  .map(function(f) { return f.set('poly_id', f.id()); });

var counts = ee.Dictionary(cropPoints.reduceColumns(ee.Reducer.frequencyHistogram(), ['class']).get('histogram'));
print('Point count by class:', counts);
print('Total input points:', cropPoints.size());

Map.centerObject(roi, 11);

// -------------------------------------------------------------------------------------
// 2. Fmask: drop cloud, cloud shadow and snow
// -------------------------------------------------------------------------------------
var mask_vnpa2_img = function(image) {
  var qa = image.select('Fmask');
  var cloud = qa.bitwiseAnd(1 << 1).neq(0);
  var cloudShadow = qa.bitwiseAnd(1 << 3).neq(0);
  var snowDetected = qa.bitwiseAnd(1 << 4).neq(0);

  var mask = ee.Image(1)
    .updateMask(cloud.not())
    .updateMask(cloudShadow.not())
    .updateMask(snowDetected.not());

  return image.updateMask(mask);
};

// -------------------------------------------------------------------------------------
// 3. Seasonal predictors (October -> October). 24 model bands + lon/lat.
// -------------------------------------------------------------------------------------
var getPredictors = function(year) {
  var start = ee.Date.fromYMD(year, 10, 1);
  var end = ee.Date.fromYMD(year + 1, 10, 1);

  var collection = ee.ImageCollection("NASA/HLS/HLSL30/v002")
    .filterBounds(roi)
    .filterDate(start, end)
    .map(mask_vnpa2_img)
    .map(function(img) {
      var optical = img.select(['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']);

      var ndvi = optical.normalizedDifference(['B5', 'B4']).rename('NDVI');
      var mndwi = optical.normalizedDifference(['B3', 'B6']).rename('MNDWI');
      var ndmi = optical.normalizedDifference(['B5', 'B6']).rename('NDMI');

      var nir = optical.select('B5');
      var red = optical.select('B4');
      var blue = optical.select('B2');

      var msavi = optical.expression(
        '(2.0 * NIR + 1.0 - sqrt((2.0 * NIR + 1.0) ** 2.0 - 8.0 * (NIR - RED))) / 2.0', {
          'NIR': optical.select('B5'),
          'RED': optical.select('B4')
        }
      ).rename('MSAVI');

      var evi = optical.expression(
        '2.5 * ((N - R) / (N + (6.0 * R) - (7.5 * B) + 1.0))', {
          'N': nir,
          'R': red,
          'B': blue
        }
      ).clamp(-1.0, 1.0).rename('EVI');

      var month = ee.Image.constant(img.date().get('month')).toFloat().rename('imgMonth');

      return img.addBands([ndvi, mndwi, msavi, ndmi, evi, month]).addBands(optical);
    });

  var maxIndices = collection.select(['NDVI', 'MSAVI', 'MNDWI', 'NDMI', 'EVI'])
    .max().rename(['maxNdvi', 'maxMsavi', 'maxMndwi', 'maxNdmi', 'maxEvi']);

  var baseIndices = collection.select(['NDVI', 'MSAVI', 'EVI'])
    .min().rename(['baseNdvi', 'baseMsavi', 'baseEvi']);

  var ampNdvi = maxIndices.select('maxNdvi').subtract(baseIndices.select('baseNdvi')).rename('ampNdvi');
  var ampEvi = maxIndices.select('maxEvi').subtract(baseIndices.select('baseEvi')).rename('ampEvi');

  var stdIndices = collection.select(['NDVI', 'EVI', 'MSAVI'])
    .reduce(ee.Reducer.stdDev())
    .rename(['stdNdvi', 'stdEvi', 'stdMsavi']);

  var p95Indices = collection.select(['NDVI', 'EVI'])
    .reduce(ee.Reducer.percentile([95]))
    .rename(['p95Ndvi', 'p95Evi']);

  var peakMonth = collection.select(['NDVI', 'imgMonth'])
    .qualityMosaic('NDVI')
    .select('imgMonth')
    .rename('peakMonth');

  var medianBands = collection.select(['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']).median();
  var slope = ee.Terrain.slope(ee.Image("NASA/NASADEM_HGT/001").select("elevation")).rename('slope');
  var coords = ee.Image.pixelLonLat();

  return ee.Image.cat([
    maxIndices, baseIndices, ampNdvi, ampEvi,
    stdIndices, p95Indices, peakMonth,
    medianBands, slope, coords
  ]);
};

// -------------------------------------------------------------------------------------
// 4. Map check: basin boundary and true-color RGB for 2023–2025
//    Bands are already reflectance in this Earth Engine collection.
// -------------------------------------------------------------------------------------
var basinOutline = ee.Image().byte().paint({featureCollection: roi, color: 1, width: 2});
Map.addLayer(basinOutline, {palette: ['FF0000']}, 'Basin boundary');

var visParamsRGB = {bands: ['B4', 'B3', 'B2'], min: 0.0, max: 0.3};
[2023, 2024, 2025].forEach(function(yr) {
  Map.addLayer(
    getPredictors(yr).clip(roi), visParamsRGB,
    'RGB HLS ' + yr + '/' + (yr + 1), yr === 2025);
});

// -------------------------------------------------------------------------------------
// 5. Point tables: one HLS_Points_{year}.csv per season
// -------------------------------------------------------------------------------------
var columns = [
  'class', 'class_name', 'poly_id', 'year_id',
  'maxNdvi', 'maxMsavi', 'maxMndwi', 'maxNdmi', 'maxEvi',
  'baseNdvi', 'baseMsavi', 'baseEvi',
  'ampNdvi', 'ampEvi',
  'stdNdvi', 'stdEvi', 'stdMsavi',
  'p95Ndvi', 'p95Evi',
  'peakMonth',
  'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'slope', 'longitude', 'latitude'
];

var years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024];

years.forEach(function(yr) {
  var samples = getPredictors(yr).sampleRegions({
    collection: cropPoints,
    properties: ['class', 'poly_id', 'class_name'],
    scale: 30,
    tileScale: 16,
    geometries: true
  }).map(function(f) { return f.set('year_id', yr); })
    .select(columns)
    .filter(ee.Filter.notNull(['.geo']));

  Export.table.toDrive({
    collection: samples,
    description: 'HLS_Points_' + yr,
    folder: 'Transcend',
    fileFormat: 'CSV'
  });
});

print('Point exports queued:', years.length, 'CSV tasks (HLS_Points_2015 … HLS_Points_2024).');

// -------------------------------------------------------------------------------------
// 6. Tiled predictor rasters: HLS_Image_{year}_Tile_{n}.tif
//    Longitude and latitude are sampled into the CSV only; they are not image bands.
// -------------------------------------------------------------------------------------
var tileSizeMeters = 185000;
var customGrid = roi.geometry().coveringGrid(ee.Projection('EPSG:3857'), tileSizeMeters);

customGrid.evaluate(function(clientCollection) {
  var features = clientCollection.features;
  print('Tiles per year:', features.length);

  years.forEach(function(yr) {
    var imgYear = getPredictors(yr).toFloat();
    var exportBands = imgYear.bandNames().removeAll(['longitude', 'latitude']);
    var exportImgYear = imgYear.select(exportBands);

    for (var i = 0; i < features.length; i++) {
      var geom = ee.Feature(features[i]).geometry();
      var sequenceId = i + 1;

      Export.image.toDrive({
        image: exportImgYear.clip(geom),
        description: 'HLS_Image_' + yr + '_Tile_' + sequenceId,
        folder: 'Transcend',
        region: geom,
        scale: 30,
        crs: 'EPSG:4674',
        maxPixels: 1e13,
        fileFormat: 'GeoTIFF'
      });
    }
  });

  print('Image exports queued for 2015–2024. Open the Tasks tab to run them.');
});
