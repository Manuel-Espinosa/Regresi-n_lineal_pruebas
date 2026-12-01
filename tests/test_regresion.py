"""python -m unittest discover tests   (necesita una GPU)."""
import unittest

import numpy as np

from regresion.datos import sintetico
from regresion.entrenador import Entrenador, crear_dispositivo, elegir_adaptador, entrenar_cpu


class EntrenadorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = crear_dispositivo(elegir_adaptador())

    def comparar(self, filas, workgroup):
        entrenador = Entrenador(self.device, filas, 0.05, workgroup)
        entrenador.entrenar(100)
        gpu = entrenador.leer()
        entrenador.destruir()
        cpu = entrenar_cpu(filas, 100, 0.05)
        np.testing.assert_allclose(gpu["weights"], cpu["weights"], atol=1e-4)
        self.assertAlmostEqual(gpu["bias"], cpu["bias"], delta=1e-4)

    def test_coincide_con_cpu(self):
        # Filas que no son múltiplo del workgroup y datos con sesgo distinto de cero.
        for n, d, workgroup in ((7, 1, 64), (1000, 5, 128), (5001, 100, 256)):
            with self.subTest(n=n, d=d, workgroup=workgroup):
                self.comparar(sintetico(n, d), workgroup)

    def test_datos_sin_centrar(self):
        filas = sintetico(2000, 3)
        filas[:, 0] += 1.5
        filas[:, -1] += 4
        self.comparar(filas, 256)


if __name__ == "__main__":
    unittest.main()
