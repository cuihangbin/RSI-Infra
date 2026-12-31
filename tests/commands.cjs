// Execute the same embedded script as github-script, with no credentials or network.
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync('.github/workflows/ci-command.yml', 'utf8');
const [, dispatch, report] = source.split('script: |\n');
const [script, reportingJob] = dispatch.split('\n  report:');
assert.match(reportingJob, /pull-requests: write/);
assert.match(reportingJob, /actions: read/);
assert.doesNotMatch(reportingJob, /actions: write|actions\/checkout/);
const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
const command = new AsyncFunction('github', 'context', 'core', script);

async function check(body, options, expected = []) {
  const pr = {
    state: 'open', user: {id: 1}, labels: [], base: {sha: 'a'.repeat(40)},
    head: {sha: 'b'.repeat(40), repo: {id: 7}, ref: 'topic'}, ...options.pr,
  };
  const comment = {id: 97, body, user: {id: 2, login: 'test', type: 'User', ...options.user}};
  const context = {repo: {owner: 'a', repo: 'b'}, payload: {issue: {number: 2}, comment}};
  const run = {
    id: 9, run_attempt: 2, event: 'pull_request', head_sha: pr.head.sha, head_repository: {id: 7},
    head_branch: 'topic', pull_requests: [{number: 2}], status: 'completed',
    conclusion: 'success', ...options.run,
  };
  const effects = [];
  const github = {
    graphql: async () => ({repository: {pullRequest: {reviewDecision: options.review}}}),
    rest: {
      pulls: {get: async () => ({data: pr})},
      repos: {getCollaboratorPermissionLevel: async () => ({
        data: {permission: options.permission || 'write'}
      })},
      actions: {
        listWorkflowRuns: async args => {
          assert.ok(body.trim().startsWith('/ci '));
          assert.equal(args.workflow_id, 'ci.yml');
          assert.equal(args.head_sha, pr.head.sha);
          assert.equal(args.event, 'pull_request');
          return {data: {workflow_runs: options.empty ? [] : [run]}};
        },
        reRunWorkflow: async args => effects.push('run ' + args.run_id),
        reRunWorkflowFailedJobs: async args => effects.push('retry ' + args.run_id),
        cancelWorkflowRun: async args => effects.push('cancel ' + args.run_id),
      },
    },
  };
  const summary = {
    addHeading() {return this}, addRaw() {return this},
    addCodeBlock(code) {effects.push(code); return this}, async write() {},
  };
  let info;
  await command(github, context, {notice() {}, summary, setOutput(key, value) {
    assert.equal(key, 'feedback');
    info = JSON.parse(value);
  }});
  assert.deepEqual(effects, expected, JSON.stringify({body, options}));
  return {info, context};
}

async function receipt({info, context}, conclusion, overrides = {}) {
  const posted = [];
  const comments = {
    async createComment(args) {
      assert.equal(args.issue_number, 2);
      posted.push(args.body);
      return {data: {id: 42}};
    },
    async updateComment(args) {
      assert.equal(args.comment_id, 42);
      posted.push(args.body);
    },
  };
  let count = 0;
  const github = {rest: {issues: comments}, async request(route, args) {
    assert.equal(args.run_id, 9);
    assert.equal(args.attempt_number, info.attempt);
    if (route.endsWith('/jobs')) {
      return {data: {jobs: [
        {name: 'test (3.12)', conclusion}, {name: 'test (3.9)', conclusion: 'success'},
        {name: '@unexpected', conclusion: 'success'},
      ]}};
    }
    if (++count === 1) throw Object.assign(new Error('not ready'), {status: 404});
    if (count === 2) return {data: {status: 'queued'}};
    return {data: {
      status: 'completed', conclusion, head_sha: info.sha, run_attempt: info.attempt,
      run_started_at: '2026-12-31T07:55:30Z', updated_at: '2026-12-31T07:55:50Z',
      ...overrides,
    }};
  }};
  const render = new AsyncFunction('github', 'context', 'process', 'setTimeout', report);
  await render(github, {...context, serverUrl: 'https://github.com'},
    {env: {FEEDBACK: JSON.stringify(info)}}, resolve => resolve());
  return posted;
}

async function testWhitespace() {
  // The job guard runs before github-script. A strict raw-body check here
  // would skip the entire job even when the handler trims its input.
  const prefixes = [...source.matchAll(/contains\(github\.event\.comment\.body, '([^']+)'\)/g)]
    .map(match => match[1]);
  for (const cmd of ['/ci run', '/ci retry', '/ci cancel', '/benchmark run', '/profile run', '/rsi run']) {
    const body = ' \t' + cmd + '\r\n';
    assert.ok(prefixes.some(prefix => body.includes(prefix)), cmd);
    await check(cmd + '\r\nextra', {});
    await check('please ' + cmd, {});
  }
  await check('  /ci retry\n', {run: {conclusion: 'failure'}}, ['retry 9']);
  await check('\t/ci cancel\r\n', {run: {status: 'queued'}}, ['cancel 9']);
  await check('/ci run\r\n/ci cancel', {});
  await check('/ci run\r\n', {permission: 'read'});
  for (const action of ['benchmark', 'profile', 'rsi']) {
    await check('/' + action + ' run\r\n', {}, [
      'python3 -I scripts/approve_gpu.py 2 97 ' + 'a'.repeat(40) + ' ' + 'b'.repeat(40) + ' ' + action,
    ]);
  }
}

async function testFeedback() {
  const rerun = await check('/ci run\r\n', {}, ['run 9']);
  const posts = await receipt(rerun, 'success');
  assert.equal(posts.length, 2);
  assert.ok(posts[0].includes('🚀 CI triggered by @test'));
  for (const text of ['✅ Python 3.9 passed', '✅ Python 3.12 passed', 'Duration: 20s',
                      'https://github.com/a/b/actions/runs/9/attempts/3']) {
    assert.ok(posts[1].includes(text), text);
  }
  assert.ok(!posts[1].includes('@unexpected'));
  await assert.rejects(receipt(rerun, 'success', {run_attempt: 4}), /Unexpected CI/);
  await assert.rejects(receipt(rerun, 'success', {head_sha: 'old'}), /Unexpected CI/);
  const retry = await check('/ci retry', {run: {conclusion: 'failure'}}, ['retry 9']);
  assert.equal(retry.info.attempt, 3);
  assert.ok((await receipt(retry, 'failure'))[1].includes('❌ Python 3.12 failed'));
  const cancel = await check('/ci cancel', {run: {status: 'queued'}}, ['cancel 9']);
  assert.equal(cancel.info.attempt, 2);
  assert.ok((await receipt(cancel, 'cancelled'))[1].includes('CI cancelled'));
  const noop = await receipt(await check('/ci retry', {}));
  assert.equal(noop.length, 1);
  assert.ok(noop[0].includes('No failed jobs'));
  assert.equal((await check('/ci run', {permission: 'read'})).info, undefined);
}

(async () => {
  await testWhitespace();
  await testFeedback();
  const author = {user: {id: 1}, permission: 'read'};
  for (const opts of [{}, {...author, pr: {labels: [{name: 'ready'}]}},
      {...author, review: 'APPROVED'}, {run: {pull_requests: [], display_title: 'CI for PR #2'}}]) {
    await check('/ci run', opts, ['run 9']);
  }
  for (const opts of [author, {permission: 'read'}, {user: {type: 'Bot'}}, {empty: true},
      {pr: {state: 'closed'}}, {run: {event: 'push'}}, {run: {head_sha: 'old'}},
      {run: {pull_requests: [{number: 20}]}}, {run: {head_repository: {id: 5}}},
      {run: {status: 'queued'}}, {run: {conclusion: 'action_required'}}]) {
    await check('/ci run', opts);
  }
  // A fork run may have no associated PRs. Require the exact title and branch.
  await check('/ci run', {run: {pull_requests: [], display_title: 'CI for PR #20'}});
  await check('/ci run', {run: {head_branch: 'other'}});
  await check('/ci run\nextra', {});
  await check('/ci retry', {});
  await check('/ci retry', {run: {conclusion: 'failure'}}, ['retry 9']);
  await check('/ci retry', {run: {conclusion: 'timed_out'}}, ['retry 9']);
  await check('/ci retry', {run: {conclusion: 'cancelled'}});
  await check('/ci cancel', {});
  await check('/ci cancel', {...author, review: 'APPROVED', run: {status: 'queued'}});
  await check('/ci cancel', {run: {status: 'in_progress'}}, ['cancel 9']);
  for (const action of ['benchmark', 'profile', 'rsi']) {
    await check('/' + action + ' run', author, [
      'python3 -I scripts/approve_gpu.py 2 97 ' + 'a'.repeat(40) + ' ' + 'b'.repeat(40) + ' ' + action,
    ]);
    await check('/' + action + ' run', {permission: 'read'});
    await check('/' + action + ' run', {user: {type: 'Bot'}});
    await check('/' + action + ' run', {pr: {state: 'closed'}});
    await check('/' + action + ' run --foo', {});
  }
  console.log('PR command tests passed');
})();
