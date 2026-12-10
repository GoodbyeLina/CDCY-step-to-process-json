import math
from pathlib import Path
import tempfile
import unittest

from extract_step import extract, mapped
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_GeomTolerance, XCAFDoc_Dimension
from OCP.XCAFDimTolObjects import (XCAFDimTolObjects_GeomToleranceObject,
    XCAFDimTolObjects_GeomToleranceType, XCAFDimTolObjects_DimensionObject,
    XCAFDimTolObjects_DimensionType)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cdcy-test-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'test.step'

    def write(self, shape):
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        self.assertEqual(writer.Write(str(self.path)), IFSelect_RetDone)

    def test_box_and_absent_pmi(self):
        self.write(BRepPrimAPI_MakeBox(10, 20, 30).Shape())
        data = extract(self.path)
        self.assertTrue(data['shape_valid'])
        self.assertAlmostEqual(data['overall']['signed_volume_mm3'], 6000)
        for actual, expected in zip(data['overall']['axis_aligned_bbox_mm']['size'], [10, 20, 30]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(data['overall']['face_count'], 6)
        self.assertEqual(data['overall']['edge_count'], 12)
        self.assertTrue(all(len(f['adjacent_face_ids']) == 4 for f in data['faces']))
        self.assertEqual(data['pmi']['status'], 'not_found_by_xde')
        self.assertIsNone(data['pmi']['design_tolerances'])

    def test_rotated_cylinder_dimensions(self):
        axis = gp_Ax2(gp_Pnt(10, 20, 30), gp_Dir(1, 1, 1))
        self.write(BRepPrimAPI_MakeCylinder(axis, 5, 20).Shape())
        data = extract(self.path)
        cylinders = [f for f in data['faces'] if f['surface_type'] == 'Cylinder']
        self.assertEqual(len(cylinders), 1)
        geo = cylinders[0]['geometry']
        self.assertAlmostEqual(geo['diameter_mm'], 10)
        self.assertAlmostEqual(geo['axial_span_mm'], 20)
        for component in geo['axis_direction']:
            self.assertAlmostEqual(component, 1/math.sqrt(3))
        self.assertAlmostEqual(data['overall']['signed_volume_mm3'], math.pi*25*20, places=6)

    def test_inch_file_normalized_to_mm(self):
        old_unit = Interface_Static.CVal_s('write.step.unit')
        Interface_Static.SetCVal_s('write.step.unit', 'INCH')
        try:
            # OCCT global write.unit also determines this writer's input unit.
            # The emitted coordinates are 1 x 2 x 3, with an INCH unit context.
            self.write(BRepPrimAPI_MakeBox(1, 2, 3).Shape())
        finally:
            Interface_Static.SetCVal_s('write.step.unit', old_unit)
        self.assertIn('CONVERSION_BASED_UNIT', self.path.read_text())
        data = extract(self.path)
        for actual, expected in zip(data['overall']['axis_aligned_bbox_mm']['size'], [25.4, 50.8, 76.2]):
            self.assertAlmostEqual(actual, expected)

    def test_semantic_pmi_roundtrip(self):
        shape = BRepPrimAPI_MakeCylinder(5, 20).Shape()
        doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
        shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        root = shapes.AddShape(shape, False)
        faces = mapped(shape, TopAbs_FACE)
        side = shapes.AddSubShape(root, faces.FindKey(1))
        cap = shapes.AddSubShape(root, faces.FindKey(2))
        tool = XCAFDoc_DocumentTool.DimTolTool_s(doc.Main())
        tol_label = tool.AddGeomTolerance()
        obj = XCAFDimTolObjects_GeomToleranceObject()
        obj.SetType(XCAFDimTolObjects_GeomToleranceType.XCAFDimTolObjects_GeomToleranceType_Flatness)
        obj.SetValue(0.02)
        XCAFDoc_GeomTolerance.Set_s(tol_label).SetObject(obj)
        tool.SetGeomTolerance(cap, tol_label)
        dim_label = tool.AddDimension()
        dim = XCAFDimTolObjects_DimensionObject()
        dim.SetType(XCAFDimTolObjects_DimensionType.XCAFDimTolObjects_DimensionType_Size_Diameter)
        dim.SetValue(10.0)
        dim.SetUpperTolValue(0.1)
        dim.SetLowerTolValue(0.05)
        XCAFDoc_Dimension.Set_s(dim_label).SetObject(dim)
        tool.SetDimension(side, dim_label)
        old_schema = Interface_Static.CVal_s('write.step.schema')
        Interface_Static.SetCVal_s('write.step.schema', 'AP242DIS')
        try:
            writer = STEPCAFControl_Writer()
            writer.SetDimTolMode(True)
            self.assertTrue(writer.Transfer(doc))
            self.assertEqual(writer.Write(str(self.path)), IFSelect_RetDone)
        finally:
            Interface_Static.SetCVal_s('write.step.schema', old_schema)
        data = extract(self.path)
        self.assertEqual(data['pmi']['status'], 'semantic_pmi_present')
        tolerances = data['pmi']['geometric_tolerances']
        self.assertEqual(len(tolerances), 1)
        self.assertIn('Flatness', tolerances[0]['type'])
        self.assertAlmostEqual(tolerances[0]['value'], 0.02)
        self.assertTrue(tolerances[0]['shape_labels']['first'])
        dimensions = data['pmi']['dimensions']
        self.assertEqual(len(dimensions), 1)
        self.assertAlmostEqual(dimensions[0]['values'][0], 10)
        self.assertAlmostEqual(dimensions[0]['plus_minus']['upper_tolerance'], 0.1)
        self.assertAlmostEqual(dimensions[0]['plus_minus']['lower_tolerance'], 0.05)


if __name__ == '__main__':
    unittest.main()
