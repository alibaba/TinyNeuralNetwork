import os
import re
import unittest
import gc
import tempfile

import torch
import torch.nn as nn

from tinynn.graph.tracer import module_constructor_lines, trace, model_tracer
from common_utils import collect_custom_models, collect_torchvision_models, prepare_inputs, IS_CI


BLACKLIST = (
    'swin.*',
    'vit.*',
)

CI_BLACKLIST = ('regnet_y_128gf',)


class TestModelMeta(type):
    @classmethod
    def __prepare__(mcls, name, bases):
        d = dict()
        test_classes = collect_torchvision_models()
        for test_class in test_classes:
            test_name = f'test_torchvision_model_{test_class.__name__}'
            for eliminate_dead_graph in (False, True):
                simple_test_name = test_name + '_simple'
                if eliminate_dead_graph:
                    simple_test_name += '_edg'
                d[simple_test_name] = mcls.build_model_test(test_class, eliminate_dead_graph)

        test_classes = collect_custom_models()
        for test_class in test_classes:
            test_name = f'test_custom_model_{test_class.__name__}'
            for eliminate_dead_graph in (False, True):
                simple_test_name = test_name + '_simple'
                if eliminate_dead_graph:
                    simple_test_name += '_edg'
                d[simple_test_name] = mcls.build_model_test(test_class, eliminate_dead_graph)
        return d

    @classmethod
    def build_model_test(cls, model_class, eliminate_dead_graph):
        def f(self):
            model_name = model_class.__name__
            model_file = model_name
            model_file += '_simple'
            if eliminate_dead_graph:
                model_file += '_edg'

            for item in BLACKLIST:
                if re.match(item, model_name):
                    raise unittest.SkipTest('IN BLACKLIST')

            if IS_CI:
                for item in CI_BLACKLIST:
                    if re.match(item, model_name):
                        raise unittest.SkipTest('IN CI BLACKLIST')

            if os.path.exists(f'out/{model_file}.py'):
                raise unittest.SkipTest('TESTED')

            with model_tracer():
                m = model_class()
                m.eval()

                inputs = prepare_inputs(m)
                graph = trace(m, inputs, eliminate_dead_graph=eliminate_dead_graph)
                self.assertTrue(
                    graph.generate_code(f'out/{model_file}.py', f'out/{model_file}.pth', model_name, check=True)
                )

                # Remove the weights file to save space
                os.unlink(f'out/{model_file}.pth')

            if IS_CI:
                del m
                del graph
                del inputs
                gc.collect()

        return f


class TestModel(unittest.TestCase, metaclass=TestModelMeta):
    pass


class TestConstructorLines(unittest.TestCase):
    def test_stale_constructor_line_is_not_used(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('scale', torch.ones(1, 4))

            def forward(self, x):
                return x * self.scale

        with model_tracer():
            graph = trace(Net(), torch.randn(1, 4))
            # What a freed module leaves behind when the buffer's ConstantNode reuses its id()
            module_constructor_lines[id(graph.constant_nodes[0].module)] = 'torch.nn.Identity()'
            with tempfile.TemporaryDirectory() as d:
                graph.generate_code(f'{d}/net.py', f'{d}/net.pth', 'Net')
                with open(f'{d}/net.py') as f:
                    code = f.read()

        self.assertIn('register_buffer("scale"', code)
        self.assertNotIn('Identity', code)


if __name__ == '__main__':
    unittest.main()
