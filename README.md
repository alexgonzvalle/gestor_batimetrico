# gestor_batimetrico

Scientific Python package for loading, interpolating, merging, exporting, and visualizing bathymetric datasets.

## Installation

```bash
pip install git+https://github.com/user/repository.git
```

For local development:

```bash
pip install -e .[dev]
```

## Dependencies

- `numpy`
- `scipy`
- `xarray`
- `pyproj`
- `utm`
- `matplotlib`

## Minimal example

```python
from Bathymetry import Bathymetry

bathy = Bathymetry(source_crs="EPSG:3395")
bathy.load_file("example.xyz", z_neg=True)
bathy.to_grid(size_mesh=200)
bathy.crop(lon_min=-3.95, lat_min=43.45, lon_max=-3.65, lat_max=43.60)
bathy.save_nc("subset.nc")
```

## Public API

- `Bathymetry.Bathymetry`: main dataset container and workflow entry point.

Use `from Bathymetry import Bathymetry` in client code.

## Fusión exacta e integración CLIMPORT

`merge` devuelve puntos multirresolución sin interpolar ni deduplicar. Conserva
el orden, coordenadas y valores del detalle, incluidos NaN. Elimina TODAS las
muestras generales cubiertas por `scope`, incluso en huecos. Fuera conserva las
muestras generales. Las coordenadas deben estar en el mismo CRS.

Para rejillas el ámbito predeterminado es el rectángulo cerrado entre los extremos
de los ejes (no media celda adicional). NoData debe ser NaN o estar declarado en
`missing_value`/`_FillValue`. Para nubes es obligatorio proporcionar `scope` como
geometría Shapely o GeoJSON Polygon/MultiPolygon; nunca se calcula convex hull.
`holes` declara vacíos dentro del ámbito: debe incluirse esa superficie en scope.
Los anillos interiores de scope significan fuera del ámbito y conservan la general.
Las muestras finitas dentro de holes se rechazan por contradictorias.

```python
from shapely.geometry import box

fusion = general.merge(detalle, scope=ambito_geojson, holes=huecos_geojson)
fusion.save_nc('fusion_original.nc')
recargada = Bathymetry()
recargada.load_file('fusion_original.nc', z_neg=False)
fusion.plot()  # puntos, sin superficies que conecten zonas

# Solo si el modelo necesita interpolación, producto independiente:
modelo = fusion.interpolated_grid(size_mesh=500)
modelo.save_nc('entrada_modelo_500.nc')
```

En CLIMPORT sustituir cada `fusion.to_grid(size_mesh=500)` por la creación de
`modelo` anterior y dirigir exclusivamente las salidas del modelo a esa copia.
Guardar y visualizar la fusión original directamente. `to_grid` sobre una fusión
se rechaza; XYZ también se rechaza porque pierde la geometría. NetCDF guarda el
historial de ámbitos y huecos en `merge_domains` y todas las muestras NoData.
La interpolación del modelo puede rellenar huecos deliberadamente; nunca altera
la fusión. CLIMPORT no está incluido en este repositorio: estas llamadas deben
adaptarse allí. Los métodos de superficie 3D requieren rejilla; para la fusión
usar la vista de puntos.
