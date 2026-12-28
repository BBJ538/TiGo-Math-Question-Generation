"""Offline setup tests. No real gateway or saved credential is accessed."""
import ctypes as ct
import unittest
from unittest.mock import Mock, patch
import deepseek_gateway as g


class GatewayTest(unittest.TestCase):
    def test_windows_types(self):
        self.assertEqual(ct.sizeof(g.Credential), 80 if ct.sizeof(ct.c_void_p)==8 else 52)
        self.assertTrue(g.vault().CredWriteW)

    def test_setup(self):
        lib=Mock()
        def save(ptr,flags):
            c=ct.cast(ptr,ct.POINTER(g.Credential)).contents
            self.assertEqual(c.TargetName,g.TARGET)
            self.assertEqual(c.Type,1)
            self.assertEqual(c.Persist,2)
            self.buf=ct.create_string_buffer(ct.string_at(c.CredentialBlob,c.CredentialBlobSize))
            self.cred=g.Credential(UserName=c.UserName,CredentialBlobSize=c.CredentialBlobSize,
                                   CredentialBlob=ct.addressof(self.buf))
            return 1
        def read(name,kind,flags,out):
            self.assertEqual(name,g.TARGET)
            ct.cast(out,ct.POINTER(ct.POINTER(g.Credential)))[0]=ct.pointer(self.cred)
            return 1
        lib.CredWriteW.side_effect=save
        lib.CredReadW.side_effect=read
        with patch.object(g,"vault",return_value=lib),patch.object(g,"getpass",return_value="dummy-local-value"), \
             patch.object(g.sys.stdin,"isatty",return_value=True),patch("builtins.input",return_value="1"), \
             patch.object(g,"api",return_value={"data":[{"id":"other"},{"id":"vendor/deepseek-sample"}]}), \
             patch("builtins.print") as output:
            g.setup()
            self.assertEqual(g.load_config(),("vendor/deepseek-sample","dummy-local-value"))
            self.assertNotIn("dummy-local-value",str(output.call_args_list))

    @patch.object(g.requests,"Session")
    def test_routes(self,factory):
        session=factory.return_value.__enter__.return_value
        response=session.get.return_value
        response.status_code=401
        with self.assertRaisesRegex(g.ConfigError,"401"):
            g.api("dummy")
        session.get.assert_called_once_with("https://maas.qianwenaiapi.com/compatible-mode/v1/models",
                                            timeout=(8,20),allow_redirects=False)
        session.post.assert_not_called()
        response.status_code=302
        with self.assertRaises(g.ConfigError):
            g.api("dummy")
        response.status_code=404
        self.assertIsNone(g.model_list("dummy"))
        response.status_code=200
        response.json.return_value={"data":[{"id":"DeepSeek-test"},{"id":"other"}]}
        self.assertIn("DeepSeek-test",g.model_list("dummy"))
        session.post.return_value.status_code=200
        session.post.return_value.json.return_value={"choices":[{}]}
        g.api("dummy",test_model="alias")
        args=session.post.call_args
        self.assertEqual(args.args[0],g.BASE+"/chat/completions")
        self.assertIs(args.kwargs["allow_redirects"],False)
        self.assertEqual(args.kwargs["json"]["max_tokens"],32)
        self.assertEqual(args.kwargs["json"]["model"],"alias")


if __name__=="__main__":
    unittest.main()
