import test from 'node:test';
import assert from 'node:assert/strict';
import {activeView} from '../../../orrery-zero/ops/neural_map/dock_views.mjs';

test('The selected header view tracks the actual open panels, including a hidden comparison', () => {
  for (const compare of [false, true]) {
    assert.equal(activeView(false,compare,false),'explore');
    assert.equal(activeView(true,compare,true),'training');
    assert.equal(activeView(false,compare,true),'training');
  }
  assert.equal(activeView(true,false,false),'prompt');
  assert.equal(activeView(true,true,false),'compare');
});
