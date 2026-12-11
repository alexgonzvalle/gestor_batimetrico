import numpy as np
import pytest
import xarray as xr
from shapely.geometry import box, Polygon, MultiPolygon
from Bathymetry import Bathymetry

@pytest.mark.parametrize('scope', [box(1,1,3,3), Polygon([(1,1),(3,1),(3,3),(2.5,3),(2.5,1.5),(1.5,1.5),(1.5,3),(1,3)]), MultiPolygon([box(1,1,1.5,3),box(2.5,1,3,3)])])
def test_exact_domains(scope, tmp_path):
    from shapely.geometry import Point
    x,y=np.meshgrid(np.arange(5.),np.arange(5.))
    base=Bathymetry.from_dataset(xr.Dataset({'elevation':(('lat','lon'), x+y)},coords={'lon':np.arange(5.),'lat':np.arange(5.)}))
    detail=Bathymetry.from_dataset(xr.Dataset({'elevation':('point',[-99.,np.nan])},coords={'lon':('point',[1.,3.]),'lat':('point',[1.,3.])}))
    result=base.merge(detail,scope=scope)
    keep=np.array([not scope.covers(Point(a,b)) for a,b in zip(x.ravel(),y.ravel())])
    np.testing.assert_array_equal(result.ds.lon, np.r_[x.ravel()[keep],1.,3.])
    np.testing.assert_array_equal(result.ds.elevation,np.r_[(x+y).ravel()[keep],-99.,np.nan])
    path=tmp_path/'merged.nc';result.save_nc(path)
    loaded=Bathymetry();loaded.load_file(path,z_neg=False)
    xr.testing.assert_equal(result.ds,loaded.ds)
    with pytest.raises(ValueError): result.to_grid(5)
    model=result.interpolated_grid(5)
    assert result.ds.elevation.dims==('point',)

def test_grid_nodata_and_central_hole(tmp_path):
    base=Bathymetry.from_dataset(xr.Dataset({'elevation':(('lat','lon'),np.ones((5,5)))},coords={'lon':range(5),'lat':range(5)}))
    z=np.arange(9.).reshape(3,3);z[1,1]=np.nan
    detail=Bathymetry.from_dataset(xr.Dataset({'elevation':(('lat','lon'),z)},coords={'lon':[1.,2.,3.],'lat':[1.,2.,3.]}))
    result=base.merge(detail,holes=box(1.75,1.75,2.25,2.25))
    np.testing.assert_array_equal(result.ds.elevation[-9:],z.ravel())
    assert result.ds.sizes['point']==25
    path=tmp_path/'grid.nc';result.save_nc(path)
    loaded=Bathymetry();loaded.load_file(path,z_neg=False)
    xr.testing.assert_equal(result.ds,loaded.ds)

def test_scattered_requires_scope():
    d=Bathymetry.from_dataset(xr.Dataset({'elevation':('point',[1.,2.,3.])},coords={'lon':('point',[0.,1.,0.]),'lat':('point',[0.,0.,1.])}))
    with pytest.raises(ValueError,match='explicit scope'): d.merge(d)
