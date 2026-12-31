// Execute the same embedded script as github-script, with no credentials or network.
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync('.github/workflows/ci-command.yml', 'utf8');
const script = source.split('script: |\n')[1];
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
    id: 9, event: 'pull_request', head_sha: pr.head.sha, head_repository: {id: 7},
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
          assert.ok(body.startsWith('/ci '));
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
  await command(github, context, {notice() {}, summary});
  assert.deepEqual(effects, expected, JSON.stringify({body, options}));
}

(async () => {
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
