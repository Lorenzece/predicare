import test from 'node:test';
import assert from 'node:assert/strict';
import {displayValue,editableOptions,descriptionFor} from './src/clinical_display.js';
test('sex coding preserved but displayed as words',()=>{
 assert.equal(displayValue('sex_male',0),'Femme');
 assert.equal(displayValue('sex_male',1),'Homme');
 assert.equal(displayValue('sex_male','0'),'Femme');
});
test('numerical values carry validated units',()=>{
 assert.equal(displayValue('distance_anal_verge_cm',5,{unit:'cm'}),'5 cm');
 assert.equal(displayValue('tumor_size_mm',45,{unit:'mm'}),'45 mm');
 assert.equal(displayValue('cea_value',3.2,{unit:'ng/mL'}),'3,2 ng/mL');
 assert.equal(displayValue('rt_dose_gy',50,{unit:'Gy'}),'50 Gy');
});
test('clinical yes/no codes, unknown variables, no arbitrary guessed units',()=>{
 assert.equal(displayValue('emvi_any',0),'Non');
 assert.equal(displayValue('emvi_any',1),'Oui');
 assert.equal(displayValue('random_csv_field',5),'5');
 assert.ok(descriptionFor('emvi_any').includes('extramurale'));
 assert.deepEqual(editableOptions({key:'sex_male',values:[0,1]}),[{value:0,label:'Femme'},{value:1,label:'Homme'}]);
});
