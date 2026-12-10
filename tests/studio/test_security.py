"""Studio trust boundaries: result files are data, never server/browser authority."""
import json
from unittest.mock import patch

import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient  # noqa: E402
from ds_msp.studio.server import create_app  # noqa: E402

pytestmark = pytest.mark.req('FR-UI-003', 'NFR-SEC-001')


@pytest.fixture
def result(tmp_path):
    root = tmp_path / 'root'
    run = root / 'run'
    run.mkdir(parents=True)
    (run / 'calibration_report.json').write_text('{}')
    return root, run


@pytest.mark.parametrize('name,endpoint', [
    ('calibration_report.txt', '/api/run/file'),
    ('calibration_report.json', '/api/run'),
    ('calibration_acceptance.json', '/api/run'),
    ('calibration_manifest.json', '/api/run/fingerprint'),
])
def test_result_files_cannot_follow_links_outside_the_result(result, tmp_path, name, endpoint):
    root, run = result
    outside = tmp_path / 'outside.json'
    outside.write_text(json.dumps({'scenario': 'OUTSIDE_MARKER', 'configuration': {'entrypoint': 'OUTSIDE_MARKER'}}))
    (run / name).unlink(missing_ok=True)
    (run / name).symlink_to(outside)
    with TestClient(create_app([str(root)], read_only=True)) as client:
        response = client.get(endpoint, params={'id': '0:run', 'name': name})
        assert 'OUTSIDE_MARKER' not in response.text
        assert response.status_code in (403, 404, 422)


def test_inline_report_is_sandboxed_and_cannot_connect(result):
    root, run = result
    (run / 'report.html').write_text('<html><script>document.title="chart"</script></html>')
    with TestClient(create_app([str(root)], token='test-token', read_only=True)) as client:
        response = client.get('/api/run/file', params={'id': '0:run', 'name': 'report.html'},
                              headers={'x-dsmsp-token': 'test-token'})
    assert response.status_code == 200
    policy = response.headers.get('content-security-policy', '')
    assert 'sandbox allow-scripts' in policy
    assert 'allow-same-origin' not in policy
    assert "connect-src 'none'" in policy and "form-action 'none'" in policy
    assert response.headers.get('referrer-policy') == 'no-referrer'
    assert response.headers.get('x-content-type-options') == 'nosniff'


@pytest.mark.parametrize('token', ['', ' ', '\t'])
def test_empty_supplied_token_is_rejected_before_serving(result, token):
    from ds_msp.studio.cli import serve
    root, _ = result
    with patch('uvicorn.run') as run:
        assert serve([str(root)], host='0.0.0.0', token=token, open_browser=False) == 2
        run.assert_not_called()
    with pytest.raises(ValueError, match='token'):
        create_app([str(root)], token=token)


def test_scene_diagnostics_cannot_reference_an_outside_file(result, tmp_path):
    from ds_msp.studio.scene import frame_list
    _, run = result
    (run / 'calibration_acceptance.json').write_text(json.dumps(
        {'diagnostics': {'files': {'residuals': str(tmp_path / 'outside.npz')}}}))
    with patch('numpy.load') as load:
        with pytest.raises(PermissionError):
            frame_list(run, 0)
        load.assert_not_called()


def test_token_bootstrap_redirects_before_result_code_can_read_it(result):
    root, run = result
    (run / 'report.html').write_text('<html>report</html>')
    with TestClient(create_app([str(root)], token='secret value', read_only=True)) as client:
        response = client.get('/api/run/file', params={'id': '0:run', 'name': 'report.html',
                                                     'token': 'secret value'}, follow_redirects=False)
        assert response.status_code == 303
        assert 'token=' not in response.headers['location']
        assert 'httponly' in response.headers['set-cookie'].lower()
        assert 'secret' not in response.text
        assert client.get(response.headers['location']).status_code == 200


def test_oversized_body_is_refused_before_parsing(result):
    root, _ = result
    with TestClient(create_app([str(root)], read_only=True)) as client:
        response = client.post('/api/lensinfo/open', content=b'x',
                               headers={'x-dsmsp-studio': '1', 'Content-Length': str(25 * 1024 * 1024)})
        assert response.status_code == 413


def test_streamed_body_limit_does_not_trust_content_length():
    import asyncio
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import Response
    from starlette.routing import Route
    from ds_msp.studio.security import RequestSizeLimit

    async def endpoint(request: Request):
        await request.body()
        return Response('accepted')

    async def probe():
        sent = []
        chunks = iter([{'type': 'http.request', 'body': b'a' * 40, 'more_body': True},
                       {'type': 'http.request', 'body': b'b' * 40, 'more_body': False}])
        async def receive():
            return next(chunks)
        async def send(message):
            sent.append(message)
        app = RequestSizeLimit(Starlette(routes=[Route('/', endpoint, methods=['POST'])]), 64)
        await app({'type': 'http', 'method': 'POST', 'path': '/', 'raw_path': b'/',
                   'root_path': '', 'scheme': 'http', 'query_string': b'', 'headers': [],
                   'server': ('testserver', 80), 'client': ('testclient', 1),
                   'http_version': '1.1'}, receive, send)
        assert next(m for m in sent if m['type'] == 'http.response.start')['status'] == 413
    asyncio.run(probe())


def test_fastapi_rejects_an_oversized_chunked_upload(result):
    root, _ = result
    def chunks():
        for _ in range(25):
            yield b'x' * (1024 * 1024)
    with TestClient(create_app([str(root)], read_only=True)) as client:
        response = client.post('/api/lensinfo/open', content=chunks(),
                               headers={'x-dsmsp-studio': '1',
                                        'Content-Type': 'application/octet-stream'})
        assert response.status_code == 413


def test_repeat_checks_the_config_and_overrides_it_will_execute(result, tmp_path):
    from ds_msp.studio.jobs import JobManager, JobError
    root, run = result
    outside = tmp_path / 'outside.yml'
    outside.write_text('%YAML:1.0\n')
    config = root / 'original.yml'
    config.write_text('%YAML:1.0\nnumber_camera: 1\n')
    # The display settings are harmless; the actual replay command chooses another input.
    (run / 'calib_param.yml').write_text('%YAML:1.0\nnumber_camera: 1\n')
    (run / 'calibration_manifest.json').write_text(json.dumps({
        'configuration': {'entrypoint': 'config', 'config_path': str(config)},
        'invocation': {'replay_argv': ['--set', f'keypoints_path={outside}']}}))
    manager = JobManager([root])
    with patch.object(manager, '_enqueue') as enqueue:
        with pytest.raises(JobError):
            manager.submit_repeat('0:run', 0, 'repeat')
        enqueue.assert_not_called()
    assert not (root / 'repeat').exists()


@pytest.mark.parametrize('filename', ['../outside.yml', '/outside.yml', r'..\outside.yml'])
def test_job_camera_output_name_cannot_escape_its_result(result, filename):
    from ds_msp.studio.jobs import JobManager
    root, _ = result
    doc = JobManager([root]).prepare({'number_camera': 1, 'root_path': str(root),
                                      'camera_params_file_name': filename})
    assert any(p['key'] == 'camera_params_file_name' for p in doc['problems'])


def test_second_capture_config_cannot_bypass_input_roots(result, tmp_path):
    from ds_msp.studio.jobs import JobManager
    root, _ = result
    outside = tmp_path / 'outside.yml'
    outside.write_text('%YAML:1.0\n')
    config = root / 'second.yml'
    config.write_text(f'%YAML:1.0\nnumber_camera: 1\nkeypoints_path: "{outside}"\n')
    doc = JobManager([root]).prepare({'number_camera': 1, 'root_path': str(root),
                                      'validate_config': str(config)})
    assert any(p['key'] == 'validate_config' for p in doc['problems'])
